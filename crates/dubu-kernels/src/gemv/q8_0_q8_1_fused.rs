#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::q4_0::*;
#[allow(unused_imports)]
use super::q8_0_f16s::*;
#[allow(unused_imports)]
use super::q8_0_q8_1_base::*;

#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::q4_0::*;
#[allow(unused_imports)]
use super::q8_0_f16s::*;
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use super::*;
use crate::activation::gelu_tanh_scalar;
use crate::backend::{GpuBuffer, UmaDevice};
use half::f16;

/// Fused `B=1` `Q8_0SoA` Gate+Up+SwiGLU-OAI (`out = swiglu_oai(gate*x, up*x)` reading `x` once).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_soa_gate_up_swiglu_oai_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    alpha: f32,
    limit: f32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let r0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if r0 < rows_u {
        let mut b_idx = lane;
        while b_idx < blocks_per_row {
            let qb = b_idx * 2usize;
            let xb = b_idx * 8usize;
            let xv0 = x[xb];
            let xv1 = x[xb + 1usize];
            let xv2 = x[xb + 2usize];
            let xv3 = x[xb + 3usize];
            let xv4 = x[xb + 4usize];
            let xv5 = x[xb + 5usize];
            let xv6 = x[xb + 6usize];
            let xv7 = x[xb + 7usize];

            let p0 = r0 * vec4s_stride + qb;
            let s_idx = r0 * spr_f16 + b_idx;

            let dg = f32::cast_from(g_scales[s_idx]);
            let dot_g = q8_0_vec4_dot_4(g_qs[p0], xv0, xv1, xv2, xv3)
                + q8_0_vec4_dot_4(g_qs[p0 + 1usize], xv4, xv5, xv6, xv7);
            acc_g = fma(dg, dot_g, acc_g);

            let du = f32::cast_from(u_scales[s_idx]);
            let dot_u = q8_0_vec4_dot_4(u_qs[p0], xv0, xv1, xv2, xv3)
                + q8_0_vec4_dot_4(u_qs[p0 + 1usize], xv4, xv5, xv6, xv7);
            acc_u = fma(du, dot_u, acc_u);

            b_idx += stride;
        }
    }

    let sg = plane_sum(acc_g);
    let su = plane_sum(acc_u);
    if UNIT_POS_PLANE == 0u32 && r0 < rows_u {
        let g = f32::min(sg, limit);
        let u = f32::min(f32::max(su, -limit), limit);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-alpha * g));
        out[r0] = g * sig * (u + 1.0f32);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_1_geglu_step(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let qg0_lo = g_qs[p0];
    let qg0_hi = g_qs[p0 + 1usize];
    let dg0 = f32::cast_from(g_scales[r0 * spr_f16 + b_idx]);
    let qu0_lo = u_qs[p0];
    let qu0_hi = u_qs[p0 + 1usize];
    let du0 = f32::cast_from(u_scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let qg1_lo = if v1 { g_qs[p1] } else { Vector::new(0u32) };
    let qg1_hi = if v1 {
        g_qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let dg1 = if v1 {
        f32::cast_from(g_scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };
    let qu1_lo = if v1 { u_qs[p1] } else { Vector::new(0u32) };
    let qu1_hi = if v1 {
        u_qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let du1 = if v1 {
        f32::cast_from(u_scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot_g0 = q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
    let dot_u0 = q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
    let dot_g1 = q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
    let dot_u1 = q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

    let ag0 = fma(dg0 * xd, f32::cast_from(dot_g0), acc.extract(0usize));
    let au0 = fma(du0 * xd, f32::cast_from(dot_u0), acc.extract(1usize));
    let ag1 = fma(dg1 * xd, f32::cast_from(dot_g1), acc.extract(2usize));
    let au1 = fma(du1 * xd, f32::cast_from(dot_u1), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_1_geglu_step_full(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let qb = b_idx * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_idx];
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;

    let qg0_lo = g_qs[p0];
    let qg0_hi = g_qs[p0 + 1usize];
    let dg0 = f32::cast_from(g_scales[r0 * spr_f16 + b_idx]);
    let qu0_lo = u_qs[p0];
    let qu0_hi = u_qs[p0 + 1usize];
    let du0 = f32::cast_from(u_scales[r0 * spr_f16 + b_idx]);

    let qg1_lo = g_qs[p1];
    let qg1_hi = g_qs[p1 + 1usize];
    let dg1 = f32::cast_from(g_scales[r1 * spr_f16 + b_idx]);
    let qu1_lo = u_qs[p1];
    let qu1_hi = u_qs[p1 + 1usize];
    let du1 = f32::cast_from(u_scales[r1 * spr_f16 + b_idx]);

    let dot_g0 = q8_0_q8_1_vec4_dot_acc(qg0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32));
    let dot_u0 = q8_0_q8_1_vec4_dot_acc(qu0_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32));
    let dot_g1 = q8_0_q8_1_vec4_dot_acc(qg1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32));
    let dot_u1 = q8_0_q8_1_vec4_dot_acc(qu1_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32));

    let ag0 = fma(dg0 * xd, f32::cast_from(dot_g0), acc.extract(0usize));
    let au0 = fma(du0 * xd, f32::cast_from(dot_u0), acc.extract(1usize));
    let ag1 = fma(dg1 * xd, f32::cast_from(dot_g1), acc.extract(2usize));
    let au1 = fma(du1 * xd, f32::cast_from(dot_u1), acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}

/// 32B/lane Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) with 2x K-unrolling.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_geglu_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row0 = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) * 2u32;
    let r0 = row0 as usize;
    let r1 = r0 + 1usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let v0 = r0 < rows_u;
    let v1 = r1 < rows_u;

    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);

    if v1 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = q8_1_geglu_step_full(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                acc,
            );
        }
    } else if v0 {
        let mut b = lane;
        while b + stride < blocks_per_row {
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b + stride,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
            b += stride2;
        }
        if b < blocks_per_row {
            acc = q8_1_geglu_step(
                g_qs,
                g_scales,
                u_qs,
                u_scales,
                x_qs,
                x_scales,
                r0,
                b,
                vec4s_stride,
                spr_f16,
                v1,
                acc,
            );
        }
    }

    let sg0 = plane_sum(acc.extract(0usize));
    let su0 = plane_sum(acc.extract(1usize));
    let sg1 = plane_sum(acc.extract(2usize));
    let su1 = plane_sum(acc.extract(3usize));
    if UNIT_POS_PLANE == 0u32 {
        if v0 {
            out[r0] = gelu_tanh_scalar(sg0) * su0;
        }
        if v1 {
            out[r1] = gelu_tanh_scalar(sg1) * su1;
        }
    }
}

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per 32-row block (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    out_sums: &mut [u32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
            let mut b = lane;
            while b + stride < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b + stride,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                b += stride2;
            }
            if b < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
            }
            let sg0 = plane_sum(acc.extract(0usize));
            let su0 = plane_sum(acc.extract(1usize));
            let sg1 = plane_sum(acc.extract(2usize));
            let su1 = plane_sum(acc.extract(3usize));
            if UNIT_POS_PLANE == 0u32 {
                sh_act[off] = gelu_tanh_scalar(sg0) * su0;
                sh_act[off + 1usize] = gelu_tanh_scalar(sg1) * su1;
            }
            off += n_planes * 2usize;
        }
    }
    sync_cube();

    if comptime!(apply_fwht) {
        if plane_pos == 0usize {
            let active = lane < 32usize;
            let mut fw = select(active, sh_act[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(fw, 1u32);
            fw = select((lane & 1usize) != 0usize, p1 - fw, fw + p1);
            let p2 = plane_shuffle_xor(fw, 2u32);
            fw = select((lane & 2usize) != 0usize, p2 - fw, fw + p2);
            let p4 = plane_shuffle_xor(fw, 4u32);
            fw = select((lane & 4usize) != 0usize, p4 - fw, fw + p4);
            let p8 = plane_shuffle_xor(fw, 8u32);
            fw = select((lane & 8usize) != 0usize, p8 - fw, fw + p8);
            let p16 = plane_shuffle_xor(fw, 16u32);
            fw = select((lane & 16usize) != 0usize, p16 - fw, fw + p16);
            fw *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                fw,
                base_row < rows_u && active,
                lane,
                blk,
                0usize,
                1usize,
                out_qs,
                out_scales,
                out_sums,
                write_sums,
            );
        }
    } else if plane_pos == 0usize {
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

        if base_row < rows_u && lane < 8usize {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if lane == 0usize {
                out_scales[blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_qs[blk * 8usize + lane] = packed;
        }
    }
}

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch in 2..=8`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per `(token, 32-row block)` (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] batch_c: u32,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let n_blks = rows_u / 32usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let bc = comptime!(batch_c as usize);

    let mut sh_act = Shared::<[f32]>::new_slice(8usize * 32usize);

    if base_row < rows_u {
        let mut off = plane_pos;
        while off < 32usize {
            let r0 = base_row + off;
            let mut ag = Array::<f32>::new(8usize);
            let mut au = Array::<f32>::new(8usize);
            #[unroll]
            for t in 0..bc {
                ag[t] = 0.0f32;
                au[t] = 0.0f32;
            }
            let mut b = lane;
            while b < blocks_per_row {
                let qb = b * 2usize;
                let p0 = r0 * vec4s_stride + qb;
                let qg_lo = g_qs[p0];
                let qg_hi = g_qs[p0 + 1usize];
                let dg = f32::cast_from(g_scales[r0 * spr_f16 + b]);
                let qu_lo = u_qs[p0];
                let qu_hi = u_qs[p0 + 1usize];
                let du = f32::cast_from(u_scales[r0 * spr_f16 + b]);

                #[unroll]
                for t in 0..bc {
                    let tb = t * blocks_per_row + b;
                    let xq_lo = x_qs[tb * 2usize];
                    let xq_hi = x_qs[tb * 2usize + 1usize];
                    let xd = x_scales[tb];
                    let dot_g = q8_0_q8_1_vec4_dot_acc(
                        qg_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(qg_lo, xq_lo, 0i32),
                    );
                    let dot_u = q8_0_q8_1_vec4_dot_acc(
                        qu_hi,
                        xq_hi,
                        q8_0_q8_1_vec4_dot_acc(qu_lo, xq_lo, 0i32),
                    );
                    ag[t] = fma(dg * xd, f32::cast_from(dot_g), ag[t]);
                    au[t] = fma(du * xd, f32::cast_from(dot_u), au[t]);
                }
                b += stride;
            }
            #[unroll]
            for t in 0..bc {
                let sg = plane_sum(ag[t]);
                let su = plane_sum(au[t]);
                if UNIT_POS_PLANE == 0u32 {
                    sh_act[t * 32usize + off] = gelu_tanh_scalar(sg) * su;
                }
            }
            off += n_planes;
        }
    }
    sync_cube();

    let mut t = plane_pos;
    while t < bc {
        let idx = select(lane < 8usize, lane, 0usize);
        let base4 = t * 32usize + idx * 4usize;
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

        if base_row < rows_u && lane < 8usize {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let out_blk = t * n_blks + blk;
            if lane == 0usize {
                out_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_qs[out_blk * 8usize + lane] = packed;
        }
        t += n_planes;
    }
}

/// Single-pass `cols == 256` specialization of `hc_up` + sigmoid collapse + `Q8_1` (`B=1`).
/// Assigns `8` lanes per row (`32` rows/WG in 1 pass, 100% lane utilization, 3-step xor reduction).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_hc_up_collapse_256_q8_1_b1_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    xn: &[f32],
    out: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8_1: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let c = tid / 8usize;
    let b_blk = tid % 8usize;
    let d = blk * 32usize + c;
    let qb = b_blk * 2usize;
    let xq_lo = x_qs[qb];
    let xq_hi = x_qs[qb + 1usize];
    let xd = x_scales[b_blk];

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);
    let mut acc = 0.0f32;
    for s in 0..hc_u {
        let row = s * h_u + d;
        let p = row * vec4s_stride + qb;
        let q_lo = up_qs[p];
        let q_hi = up_qs[p + 1usize];
        let d_w = f32::cast_from(up_scales[row * spr_f16 + b_blk]);
        let dot = q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
        let mut sum_g = d_w * xd * f32::cast_from(dot);
        sum_g += plane_shuffle_xor(sum_g, 4u32);
        sum_g += plane_shuffle_xor(sum_g, 2u32);
        sum_g += plane_shuffle_xor(sum_g, 1u32);
        if b_blk == 0usize {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-sum_g));
            acc += xn[row] * sig;
        }
    }
    if b_blk == 0usize {
        sh_cur[c] = acc * inv_hc;
    }
    sync_cube();

    if write_f32 && !write_q8_1 && tid < 32usize {
        out[blk * 32usize + tid] = sh_cur[tid];
    }
    if write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_q8_scales[blk] = d;
                }
                out_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
    if write_fwht_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let mut fw = select(active, sh_cur[idx], 0.0f32);
        let p1 = plane_shuffle_xor(fw, 1u32);
        fw = select((tid & 1usize) != 0usize, p1 - fw, fw + p1);
        let p2 = plane_shuffle_xor(fw, 2u32);
        fw = select((tid & 2usize) != 0usize, p2 - fw, fw + p2);
        let p4 = plane_shuffle_xor(fw, 4u32);
        fw = select((tid & 4usize) != 0usize, p4 - fw, fw + p4);
        let p8 = plane_shuffle_xor(fw, 8u32);
        fw = select((tid & 8usize) != 0usize, p8 - fw, fw + p8);
        if active {
            sh_cur[idx] = fw;
        }
        sync_cube();
        let v16 = if active {
            let peer = sh_cur[idx ^ 16usize];
            select((tid & 16usize) != 0usize, peer - fw, fw + peer) * 0.176_776_7_f32
        } else {
            0.0f32
        };
        let mut amax = f32::abs(v16);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
            if comptime!(write_fwht_sums) {
                let mut q_sum = q;
                q_sum += plane_shuffle_xor(q_sum, 1u32);
                q_sum += plane_shuffle_xor(q_sum, 2u32);
                q_sum += plane_shuffle_xor(q_sum, 4u32);
                q_sum += plane_shuffle_xor(q_sum, 8u32);
                q_sum += plane_shuffle_xor(q_sum, 16u32);
                if tid == 0usize {
                    out_fwht_sums[blk] = u32::reinterpret(q_sum);
                }
            }
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_fwht_scales[blk] = d;
                }
                out_fwht_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Fused `B=1` `hc_up` Q8_0 x Q8_1 GEMV + sigmoid gate + `xn` HC collapse + optional `Q8_1` output.
/// Eliminates the `q4_hc_gate` global memory round-trip and saves one kernel launch per HC mix.
/// Grid: `(h / 32, 1, 1)`, `CubeDim: (256, 1, 1)` (`16` sub-groups of `16` lanes each).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    xn: &[f32],
    out: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    out_fwht_qs: &mut [u32],
    out_fwht_scales: &mut [f32],
    out_fwht_sums: &mut [u32],
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
    #[comptime] write_fwht_q8_1: bool,
    #[comptime] write_fwht_sums: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let h_u = h as usize;
    let hc_u = hc as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let blocks_per_row = (cols as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let sub_id = tid / 16usize;
    let b_lane = tid % 16usize;

    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    for pass in 0..2usize {
        let c = pass * 16usize + sub_id;
        let d = blk * 32usize + c;
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            let row = s * h_u + d;
            let row_base = row * vec4s_stride;
            let sc_base = row * spr_f16;
            let mut sum_g = 0.0f32;
            let mut b_blk = b_lane;
            while b_blk < blocks_per_row {
                let qb = b_blk * 2usize;
                let p = row_base + qb;
                let q_lo = up_qs[p];
                let q_hi = up_qs[p + 1usize];
                let d_w = f32::cast_from(up_scales[sc_base + b_blk]);
                let xq_lo = x_qs[qb];
                let xq_hi = x_qs[qb + 1usize];
                let xd = x_scales[b_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                sum_g = fma(d_w * xd, f32::cast_from(dot), sum_g);
                b_blk += 16usize;
            }
            sum_g += plane_shuffle_xor(sum_g, 8u32);
            sum_g += plane_shuffle_xor(sum_g, 4u32);
            sum_g += plane_shuffle_xor(sum_g, 2u32);
            sum_g += plane_shuffle_xor(sum_g, 1u32);
            if b_lane == 0usize {
                let sig = 1.0f32 / (1.0f32 + f32::exp(-sum_g));
                acc += xn[row] * sig;
            }
        }
        if b_lane == 0usize {
            sh_cur[c] = acc * inv_hc;
        }
    }
    sync_cube();

    if write_f32 && !write_q8_1 && tid < 32usize {
        out[blk * 32usize + tid] = sh_cur[tid];
    }
    if write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_q8_scales[blk] = d;
                }
                out_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
    if write_fwht_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let mut fw = select(active, sh_cur[idx], 0.0f32);
        let p1 = plane_shuffle_xor(fw, 1u32);
        fw = select((tid & 1usize) != 0usize, p1 - fw, fw + p1);
        let p2 = plane_shuffle_xor(fw, 2u32);
        fw = select((tid & 2usize) != 0usize, p2 - fw, fw + p2);
        let p4 = plane_shuffle_xor(fw, 4u32);
        fw = select((tid & 4usize) != 0usize, p4 - fw, fw + p4);
        let p8 = plane_shuffle_xor(fw, 8u32);
        fw = select((tid & 8usize) != 0usize, p8 - fw, fw + p8);
        if active {
            sh_cur[idx] = fw;
        }
        sync_cube();
        let v16 = if active {
            let peer = sh_cur[idx ^ 16usize];
            select((tid & 16usize) != 0usize, peer - fw, fw + peer) * 0.176_776_7_f32
        } else {
            0.0f32
        };
        let mut amax = f32::abs(v16);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(v16 * inv_d), -127.0f32, 127.0f32));
            if comptime!(write_fwht_sums) {
                let mut q_sum = q;
                q_sum += plane_shuffle_xor(q_sum, 1u32);
                q_sum += plane_shuffle_xor(q_sum, 2u32);
                q_sum += plane_shuffle_xor(q_sum, 4u32);
                q_sum += plane_shuffle_xor(q_sum, 8u32);
                q_sum += plane_shuffle_xor(q_sum, 16u32);
                if tid == 0usize {
                    out_fwht_sums[blk] = u32::reinterpret(q_sum);
                }
            }
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    out_fwht_scales[blk] = d;
                }
                out_fwht_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Fused Gate + Up + SwiGLU `Q8_0 x Q8_1` `dp4a` GEMV (`batch == 1`) emitting quantized `Q8_1`
/// directly into `(out_qs, out_scales)` per 32-row block (requires `rows % 32 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1_kernel(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    out_sums: &mut [u32],
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    cubes_x: u32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let blk = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let base_row = blk * 32usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let stride2 = stride * 2usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_act = Shared::<[f32]>::new_slice(32usize);

    if base_row < rows_u {
        let mut off = plane_pos * 2usize;
        while off < 32usize {
            let r0 = base_row + off;
            let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
            let mut b = lane;
            while b + stride < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b + stride,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
                b += stride2;
            }
            if b < blocks_per_row {
                acc = q8_1_geglu_step_full(
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    x_qs,
                    x_scales,
                    r0,
                    b,
                    vec4s_stride,
                    spr_f16,
                    acc,
                );
            }
            let sg0 = plane_sum(acc.extract(0usize));
            let su0 = plane_sum(acc.extract(1usize));
            let sg1 = plane_sum(acc.extract(2usize));
            let su1 = plane_sum(acc.extract(3usize));
            if UNIT_POS_PLANE == 0u32 {
                let s0 = sg0 / (1.0f32 + f32::exp(-sg0));
                let s1 = sg1 / (1.0f32 + f32::exp(-sg1));
                sh_act[off] = s0 * su0;
                sh_act[off + 1usize] = s1 * su1;
            }
            off += n_planes * 2usize;
        }
    }
    sync_cube();

    if comptime!(apply_fwht) {
        if plane_pos == 0usize {
            let active = lane < 32usize;
            let mut fw = select(active, sh_act[select(active, lane, 0usize)], 0.0f32);
            let p1 = plane_shuffle_xor(fw, 1u32);
            fw = select((lane & 1usize) != 0usize, p1 - fw, fw + p1);
            let p2 = plane_shuffle_xor(fw, 2u32);
            fw = select((lane & 2usize) != 0usize, p2 - fw, fw + p2);
            let p4 = plane_shuffle_xor(fw, 4u32);
            fw = select((lane & 4usize) != 0usize, p4 - fw, fw + p4);
            let p8 = plane_shuffle_xor(fw, 8u32);
            fw = select((lane & 8usize) != 0usize, p8 - fw, fw + p8);
            let p16 = plane_shuffle_xor(fw, 16u32);
            fw = select((lane & 16usize) != 0usize, p16 - fw, fw + p16);
            fw *= 0.176_776_7_f32;
            crate::hyperconn::quantize_subblock32_q8_1_inner(
                fw,
                base_row < rows_u && active,
                lane,
                blk,
                0usize,
                1usize,
                out_qs,
                out_scales,
                out_sums,
                write_sums,
            );
        }
    } else if plane_pos == 0usize {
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

        if base_row < rows_u && lane < 8usize {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if lane == 0usize {
                out_scales[blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_qs[blk * 8usize + lane] = packed;
        }
    }
}

/// Fused `B=1` `hc_down_inject` (`[hc_lr + hc, cols]`) `Q8_0 x Q8_1` GEMV + `SiLU(x/hc)` + `Q8_1` quantize.
/// Blocks `0..hc_lr/32` compute 32 rows of `hc_lo`, apply `silu(v / hc)`, and quantize to `Q8_1`.
/// Block `hc_lr/32` computes the remaining `hc` inject logit rows scaled by `1 / hc`.
/// Grid: `(hc_lr / 32 + 1, 1, 1)`, `CubeDim: 256`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_hc_down_inject_q8_1_b1_kernel(
    w_qs: &[Vector<u32, Const<4>>],
    w_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    lo_out: &mut [f32],
    inj_out: &mut [f32],
    lo_q8_qs: &mut [u32],
    lo_q8_scales: &mut [f32],
    hc_lr: u32,
    inj_dim: u32,
    hc: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lr = hc_lr as usize;
    let inj = inj_dim as usize;
    let inv_hc = 1.0f32 / f32::cast_from(hc);
    let blocks_per_row = (cols as usize) / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let total_rows = lr + inj;
    let is_inj_blk = blk * 32usize >= lr;

    let sub_id = tid / 16usize;
    let b_lane = tid % 16usize;
    let mut sh_cur = Shared::<[f32]>::new_slice(32usize);
    let mut sh_amax = Shared::<[f32]>::new_slice(2usize);

    for pass in 0..2usize {
        let c = pass * 16usize + sub_id;
        let row = blk * 32usize + c;
        if row < total_rows {
            let row_base = row * vec4s_stride;
            let sc_base = row * spr_f16;
            let mut sum_g = 0.0f32;
            let mut b_blk = b_lane;
            while b_blk < blocks_per_row {
                let qb = b_blk * 2usize;
                let p = row_base + qb;
                let q_lo = w_qs[p];
                let q_hi = w_qs[p + 1usize];
                let d_w = f32::cast_from(w_scales[sc_base + b_blk]);
                let xq_lo = x_qs[qb];
                let xq_hi = x_qs[qb + 1usize];
                let xd = x_scales[b_blk];
                let dot =
                    q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
                sum_g = fma(d_w * xd, f32::cast_from(dot), sum_g);
                b_blk += 16usize;
            }
            sum_g += plane_shuffle_xor(sum_g, 8u32);
            sum_g += plane_shuffle_xor(sum_g, 4u32);
            sum_g += plane_shuffle_xor(sum_g, 2u32);
            sum_g += plane_shuffle_xor(sum_g, 1u32);
            if b_lane == 0usize {
                let v = sum_g * inv_hc;
                if is_inj_blk {
                    inj_out[row - lr] = v;
                } else {
                    sh_cur[c] = v / (1.0f32 + f32::exp(-v));
                }
            }
        }
    }
    sync_cube();

    if !is_inj_blk && write_f32 && !write_q8_1 && tid < 32usize {
        lo_out[blk * 32usize + tid] = sh_cur[tid];
    }
    if !is_inj_blk && write_q8_1 {
        let active = tid < 32usize;
        let idx = select(active, tid, 0usize);
        let val = select(active, sh_cur[idx], 0.0f32);
        if write_f32 && active {
            lo_out[blk * 32usize + idx] = val;
        }
        let mut amax = select(active, f32::abs(val), 0.0f32);
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        if PLANE_DIM >= 32u32 {
            amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));
        } else {
            if tid == 0usize {
                sh_amax[0usize] = amax;
            }
            if tid == 16usize {
                sh_amax[1usize] = amax;
            }
            sync_cube();
            amax = f32::max(sh_amax[0usize], sh_amax[1usize]);
        }
        if active {
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));
            let b0 = u32::reinterpret(q) & 0xFFu32;
            let b1 = plane_shuffle_xor(b0, 1u32);
            let pair = b0 | (b1 << 8u32);
            let pair_hi = plane_shuffle_xor(pair, 2u32);
            if (tid % 4usize) == 0usize {
                if tid == 0usize {
                    lo_q8_scales[blk] = d;
                }
                lo_q8_qs[blk * 8usize + tid / 4usize] = pair | (pair_hi << 16u32);
            }
        }
    }
}

/// Host wrapper for fused `B=1` `hc_up` + sigmoid collapse + optional `Q8_1` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
        dev,
        up_qs,
        up_scales,
        x_qs,
        x_scales,
        xn,
        out_opt,
        out_q8_qs,
        out_q8_scales,
        None,
        hc,
        h,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

/// Host wrapper for fused `B=1` `hc_up` + sigmoid collapse + optional `Q8_1` + pre-FWHT `Q8_1` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
        dev,
        up_qs,
        up_scales,
        x_qs,
        x_scales,
        xn,
        out_opt,
        out_q8_qs,
        out_q8_scales,
        out_fwht_q8.map(|(q, s)| (q, s, None)),
        hc,
        h,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

/// Fused `B=1` `hc_up_collapse` emitting optional `f32`, `Q8_1`, and FWHT + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    out_fwht_q8: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        h.is_multiple_of(32) && cols.is_multiple_of(32) && dev.profile.plane_dim >= 32,
        "gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1 requires h%32==0, cols%32==0, plane_dim>=32"
    );
    let write_f32 = out_opt.is_some();
    let write_q8_1 = out_q8_qs.is_some() && out_q8_scales.is_some();
    let write_fwht_q8_1 = out_fwht_q8.is_some();
    assert!(
        write_f32 || write_q8_1 || write_fwht_q8_1,
        "gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1 needs at least one output"
    );
    let out = out_opt.unwrap_or(xn);
    let q8_qs = out_q8_qs.unwrap_or(x_qs);
    let q8_sc = out_q8_scales.unwrap_or(x_scales);
    let (fw_qs, fw_sc, fw_sm_opt) = out_fwht_q8.unwrap_or((q8_qs, q8_sc, None));
    let write_fwht_sums = fw_sm_opt.is_some();
    let fw_sm = fw_sm_opt.unwrap_or(fw_qs);
    if cols == 256 {
        unsafe {
            gemv_q8_0_q8_1_hc_up_collapse_256_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((h / 32) as u32, 1, 1),
                CubeDim::new_1d(256),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                xn.as_arg(),
                out.as_arg(),
                q8_qs.as_arg(),
                q8_sc.as_arg(),
                fw_qs.as_arg(),
                fw_sc.as_arg(),
                fw_sm.as_arg(),
                hc as u32,
                h as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                write_f32,
                write_q8_1,
                write_fwht_q8_1,
                write_fwht_sums,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((h / 32) as u32, 1, 1),
            CubeDim::new_1d(256),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            xn.as_arg(),
            out.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            fw_qs.as_arg(),
            fw_sc.as_arg(),
            fw_sm.as_arg(),
            hc as u32,
            h as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
            write_fwht_q8_1,
            write_fwht_sums,
        );
    }
    dev.record_launch();
}

/// Fused `B=1` `hc_down_inject` (`[hc_lr + hc, cols]`) `Q8_0 x Q8_1` GEMV + `SiLU(x/hc)` + `Q8_1` quantize.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_hc_down_inject_q8_1_b1(
    dev: &UmaDevice,
    w_qs: &GpuBuffer,
    w_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        hc_lr.is_multiple_of(32)
            && inj_dim <= 32
            && cols.is_multiple_of(32)
            && dev.profile.plane_dim >= 32,
        "gemv_q8_0_q8_1_hc_down_inject_q8_1_b1 requires hc_lr%32==0, inj_dim<=32, cols%32==0, plane_dim>=32"
    );
    let write_f32 = lo_out.is_some();
    let write_q8_1 = lo_q8_qs.is_some() && lo_q8_scales.is_some();
    assert!(
        write_f32 || write_q8_1,
        "gemv_q8_0_q8_1_hc_down_inject_q8_1_b1 needs at least one lo output"
    );
    let lo_f32 = lo_out.unwrap_or(inj_out);
    let q8_qs = lo_q8_qs.unwrap_or(x_qs);
    let q8_sc = lo_q8_scales.unwrap_or(x_scales);
    let blocks_lr = hc_lr / 32;
    let grid_x = (blocks_lr + usize::from(inj_dim > 0)) as u32;
    unsafe {
        gemv_q8_0_q8_1_hc_down_inject_q8_1_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(grid_x, 1, 1),
            CubeDim::new_1d(256),
            w_qs.as_vec4_arg(),
            w_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            lo_f32.as_arg(),
            inj_out.as_arg(),
            q8_qs.as_arg(),
            q8_sc.as_arg(),
            hc_lr as u32,
            inj_dim as u32,
            hc as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    debug_assert!(
        dev.supports_f16
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    unsafe {
        gemv_q8_0_q8_1_gate_up_geglu_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_swiglu_oai_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    alpha: f32,
    limit: f32,
) {
    debug_assert!(
        dev.supports_f16
            && cols.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim.max(1) * 2).min(dev.max_units_per_cube);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 1);
    unsafe {
        gemv_q8_0_soa_gate_up_swiglu_oai_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            cubes_x,
            alpha,
            limit,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        None,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
    );
}

/// Fused Gate + Up + GeGLU + FWHT_32 + `Q8_1_BlockSum` for `Q8_0` Gate/Up feeding v3 `down_proj`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        dev.profile.plane_dim >= 32,
        "fwht geglu blocksum requires plane_dim >= 32"
    );
    gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        Some(out_sums),
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_inner_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums_opt: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    apply_fwht: bool,
) {
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        out_sums_opt,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        apply_fwht,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums_opt: Option<&GpuBuffer>,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    apply_fwht: bool,
    use_swiglu: bool,
) {
    debug_assert!(
        dev.supports_f16
            && rows.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let total_blocks = (rows / 32).max(1) as u32;
    let cubes_y = total_blocks.div_ceil(65535).max(1);
    let cubes_x = total_blocks.div_ceil(cubes_y).min(65535).max(1);
    let write_sums = out_sums_opt.is_some();
    let out_sums = out_sums_opt.unwrap_or(out_qs);
    unsafe {
        if use_swiglu {
            gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                out_sums.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                apply_fwht,
                write_sums,
            );
        } else {
            gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_f16_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                out_qs.as_arg(),
                out_scales.as_arg(),
                out_sums.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
                apply_fwht,
                write_sums,
            );
        }
    }
    dev.record_launch();
}

/// Fused Gate + Up + SwiGLU `Q8_0 x Q8_1` `dp4a` GEMV for `batch == 1`, writing quantized `Q8_1`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_swiglu_q8_1_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        None,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
        true,
    );
}

/// Fused Gate + Up + SwiGLU + FWHT_32 + `Q8_1_BlockSum` for `Q8_0` Gate/Up feeding v3 `down_proj`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_swiglu_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    out_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    assert!(
        dev.profile.plane_dim >= 32,
        "fwht swiglu blocksum requires plane_dim >= 32"
    );
    gemv_q8_0_q8_1_gate_up_act_q8_1_inner_b1(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x_qs,
        x_scales,
        out_qs,
        out_scales,
        Some(out_sums),
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
        true,
    );
}

/// Fused Gate + Up + GeGLU `Q8_0 x Q8_1` `dp4a` GEMV for `batch in 2..=8`,
/// writing quantized `Q8_1` intermediates directly into `(out_qs, out_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
    dev: &UmaDevice,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out_qs: &GpuBuffer,
    out_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    assert!((2..=8).contains(&batch));
    debug_assert!(
        dev.supports_f16
            && rows.is_multiple_of(32)
            && g_qs.len.is_multiple_of(4)
            && u_qs.len.is_multiple_of(4)
            && x_qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let cube_dim = dev.cube_dim_1d(desired_cdim);
    let total_blocks = (rows / 32).max(1) as u32;
    let cubes_y = total_blocks.div_ceil(65535).max(1);
    let cubes_x = total_blocks.div_ceil(cubes_y).min(65535).max(1);
    unsafe {
        gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            g_qs.as_vec4_arg(),
            g_scales.as_f16_arg(),
            u_qs.as_vec4_arg(),
            u_scales.as_f16_arg(),
            x_qs.as_vec4_arg(),
            x_scales.as_arg(),
            out_qs.as_arg(),
            out_scales.as_arg(),
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            cubes_x,
            batch as u32,
        );
    }
    dev.record_launch();
}
