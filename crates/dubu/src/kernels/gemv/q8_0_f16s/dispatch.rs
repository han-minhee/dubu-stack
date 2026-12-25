use super::super::q8_0_q8_1_base::*;
use super::super::*;
use super::{
    gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel, gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel,
    gemv_q8_0_soa_coalesced_single_b1_f16s_kernel, gemv_q8_0_soa_fullblk_quad_b1_kernel,
    gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel, gemv_q8_0_soa_gate_up_geglu_b1_kernel,
    gemv_q8_0_soa_kernel, gemv_q8_0_soa_row_quad_b1_kernel, gemv_q8_0_soa_row_quad_vec4_b1_kernel,
};
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use half::f16;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q8_0_vec4_dot_4(
    q: Vector<u32, Const<4>>,
    xv0: Vector<f32, Const<4>>,
    xv1: Vector<f32, Const<4>>,
    xv2: Vector<f32, Const<4>>,
    xv3: Vector<f32, Const<4>>,
) -> f32 {
    let mut dot = 0.0f32;
    #[unroll]
    for wi in 0..4usize {
        let qw = q.extract(wi);
        let xv = select(
            wi == 0usize,
            xv0,
            select(wi == 1usize, xv1, select(wi == 2usize, xv2, xv3)),
        );
        dot = fma(sign_extend_i8(qw), xv.extract(0usize), dot);
        dot = fma(sign_extend_i8(qw >> 8u32), xv.extract(1usize), dot);
        dot = fma(sign_extend_i8(qw >> 16u32), xv.extract(2usize), dot);
        dot = fma(sign_extend_i8(qw >> 24u32), xv.extract(3usize), dot);
    }
    dot
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn q8_0_fullblk_dot(
    qs: &[Vector<u32, Const<4>>],
    scales: &[u32],
    row: usize,
    b_idx: usize,
    vec4s_per_row: usize,
    spr_u: usize,
    xv0: Vector<f32, Const<4>>,
    xv1: Vector<f32, Const<4>>,
    xv2: Vector<f32, Const<4>>,
    xv3: Vector<f32, Const<4>>,
    xv4: Vector<f32, Const<4>>,
    xv5: Vector<f32, Const<4>>,
    xv6: Vector<f32, Const<4>>,
    xv7: Vector<f32, Const<4>>,
) -> f32 {
    let sw = scales[row * spr_u + b_idx / 2usize];
    let d = select(
        (b_idx % 2usize) != 0usize,
        unpack_f16_hi(sw),
        unpack_f16_lo(sw),
    );
    let q_base = row * vec4s_per_row + b_idx * 2usize;
    let d_lo = q8_0_vec4_dot_4(qs[q_base], xv0, xv1, xv2, xv3);
    let d_hi = q8_0_vec4_dot_4(qs[q_base + 1usize], xv4, xv5, xv6, xv7);
    d * (d_lo + d_hi)
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_pair_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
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
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let q1_lo = if v1 { qs[p1] } else { Vector::new(0u32) };
    let q1_hi = if v1 {
        qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d1 = if v1 {
        f32::cast_from(scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(0usize, fma(d0, dot0, acc.extract(0usize)));
    out.insert(1usize, fma(d1, dot1, acc.extract(1usize)));
    out
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_pair_f16s_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<2>>,
) -> Vector<f32, Const<2>> {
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
    let r1 = r0 + 1usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);
    let q1_lo = qs[p1];
    let q1_hi = qs[p1 + 1usize];
    let d1 = f32::cast_from(scales[r1 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);

    let mut out = Vector::<f32, Const<2>>::empty();
    out.insert(0usize, fma(d0, dot0, acc.extract(0usize)));
    out.insert(1usize, fma(d1, dot1, acc.extract(1usize)));
    out
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_single_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: f32,
) -> f32 {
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
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    fma(d0, dot0, acc)
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_quad_f16s_step(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    v2: bool,
    v3: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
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
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;

    let p0 = r0 * vec4s_stride + qb;
    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);

    let p1 = r1 * vec4s_stride + qb;
    let q1_lo = if v1 { qs[p1] } else { Vector::new(0u32) };
    let q1_hi = if v1 {
        qs[p1 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d1 = if v1 {
        f32::cast_from(scales[r1 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let p2 = r2 * vec4s_stride + qb;
    let q2_lo = if v2 { qs[p2] } else { Vector::new(0u32) };
    let q2_hi = if v2 {
        qs[p2 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d2 = if v2 {
        f32::cast_from(scales[r2 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let p3 = r3 * vec4s_stride + qb;
    let q3_lo = if v3 { qs[p3] } else { Vector::new(0u32) };
    let q3_hi = if v3 {
        qs[p3 + 1usize]
    } else {
        Vector::new(0u32)
    };
    let d3 = if v3 {
        f32::cast_from(scales[r3 * spr_f16 + b_idx])
    } else {
        0.0f32
    };

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);
    let dot2 =
        q8_0_vec4_dot_4(q2_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q2_hi, xv4, xv5, xv6, xv7);
    let dot3 =
        q8_0_vec4_dot_4(q3_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q3_hi, xv4, xv5, xv6, xv7);

    let a0 = fma(d0, dot0, acc.extract(0usize));
    let a1 = fma(d1, dot1, acc.extract(1usize));
    let a2 = fma(d2, dot2, acc.extract(2usize));
    let a3 = fma(d3, dot3, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_quad_f16s_step_full(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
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
    let r1 = r0 + 1usize;
    let r2 = r0 + 2usize;
    let r3 = r0 + 3usize;

    let p0 = r0 * vec4s_stride + qb;
    let p1 = r1 * vec4s_stride + qb;
    let p2 = r2 * vec4s_stride + qb;
    let p3 = r3 * vec4s_stride + qb;

    let q0_lo = qs[p0];
    let q0_hi = qs[p0 + 1usize];
    let d0 = f32::cast_from(scales[r0 * spr_f16 + b_idx]);
    let q1_lo = qs[p1];
    let q1_hi = qs[p1 + 1usize];
    let d1 = f32::cast_from(scales[r1 * spr_f16 + b_idx]);
    let q2_lo = qs[p2];
    let q2_hi = qs[p2 + 1usize];
    let d2 = f32::cast_from(scales[r2 * spr_f16 + b_idx]);
    let q3_lo = qs[p3];
    let q3_hi = qs[p3 + 1usize];
    let d3 = f32::cast_from(scales[r3 * spr_f16 + b_idx]);

    let dot0 =
        q8_0_vec4_dot_4(q0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q0_hi, xv4, xv5, xv6, xv7);
    let dot1 =
        q8_0_vec4_dot_4(q1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q1_hi, xv4, xv5, xv6, xv7);
    let dot2 =
        q8_0_vec4_dot_4(q2_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q2_hi, xv4, xv5, xv6, xv7);
    let dot3 =
        q8_0_vec4_dot_4(q3_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(q3_hi, xv4, xv5, xv6, xv7);

    let a0 = fma(d0, dot0, acc.extract(0usize));
    let a1 = fma(d1, dot1, acc.extract(1usize));
    let a2 = fma(d2, dot2, acc.extract(2usize));
    let a3 = fma(d3, dot3, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, a0);
    out.insert(1usize, a1);
    out.insert(2usize, a2);
    out.insert(3usize, a3);
    out
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_geglu_f16s_step(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    v1: bool,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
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

    let dot_g0 =
        q8_0_vec4_dot_4(qg0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg0_hi, xv4, xv5, xv6, xv7);
    let dot_u0 =
        q8_0_vec4_dot_4(qu0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu0_hi, xv4, xv5, xv6, xv7);
    let dot_g1 =
        q8_0_vec4_dot_4(qg1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg1_hi, xv4, xv5, xv6, xv7);
    let dot_u1 =
        q8_0_vec4_dot_4(qu1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu1_hi, xv4, xv5, xv6, xv7);

    let ag0 = fma(dg0, dot_g0, acc.extract(0usize));
    let au0 = fma(du0, dot_u0, acc.extract(1usize));
    let ag1 = fma(dg1, dot_g1, acc.extract(2usize));
    let au1 = fma(du1, dot_u1, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn coalesced_geglu_f16s_step_full(
    g_qs: &[Vector<u32, Const<4>>],
    g_scales: &[f16],
    u_qs: &[Vector<u32, Const<4>>],
    u_scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    r0: usize,
    b_idx: usize,
    vec4s_stride: usize,
    spr_f16: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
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

    let dot_g0 =
        q8_0_vec4_dot_4(qg0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg0_hi, xv4, xv5, xv6, xv7);
    let dot_u0 =
        q8_0_vec4_dot_4(qu0_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu0_hi, xv4, xv5, xv6, xv7);
    let dot_g1 =
        q8_0_vec4_dot_4(qg1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qg1_hi, xv4, xv5, xv6, xv7);
    let dot_u1 =
        q8_0_vec4_dot_4(qu1_lo, xv0, xv1, xv2, xv3) + q8_0_vec4_dot_4(qu1_hi, xv4, xv5, xv6, xv7);

    let ag0 = fma(dg0, dot_g0, acc.extract(0usize));
    let au0 = fma(du0, dot_u0, acc.extract(1usize));
    let ag1 = fma(dg1, dot_g1, acc.extract(2usize));
    let au1 = fma(du1, dot_u1, acc.extract(3usize));
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, ag0);
    out.insert(1usize, au0);
    out.insert(2usize, ag1);
    out.insert(3usize, au1);
    out
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_geglu_b1_strided(
    dev: &Device,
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
) {
    let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 2);
    if dev.supports_f16 && qs_row_stride_u32.is_multiple_of(4) {
        unsafe {
            gemv_q8_0_soa_gate_up_geglu_b1_f16s_kernel::launch_unchecked(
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
            );
        }
    } else {
        unsafe {
            gemv_q8_0_soa_gate_up_geglu_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                g_qs.as_vec4_arg(),
                g_scales.as_arg(),
                u_qs.as_vec4_arg(),
                u_scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_gate_up_geglu_b1(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    gemv_q8_0_soa_gate_up_geglu_b1_strided(
        dev,
        g_qs,
        g_scales,
        u_qs,
        u_scales,
        x,
        out,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_f16s_b1_with_rpp(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    rpp: u32,
    desired_cdim: u32,
) {
    debug_assert!(
        dev.supports_f16
            && qs.len.is_multiple_of(4)
            && x.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
    );
    let eff_rpp = if matches!(rpp, 1 | 2 | 4) { rpp } else { 4 };
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, eff_rpp);
    unsafe {
        match eff_rpp {
            1 => gemv_q8_0_soa_coalesced_single_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            2 => gemv_q8_0_soa_coalesced_pair_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
            _ => gemv_q8_0_soa_coalesced_quad_b1_f16s_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            ),
        }
    }
    dev.record_launch();
}
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa_strided(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    if crate::kernels::cpu_q8::try_linear(
        dev,
        qs,
        scales,
        x,
        out,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        batch,
    ) {
        return;
    }
    assert!((1..=MAX_GEMV_BATCH).contains(&batch));
    if batch == 1 && rows >= 64 && x.len.is_multiple_of(4) {
        if dev.supports_f16
            && cols >= 1024
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let (rpp, desired_cdim) = gemv_q8_b1_tuning(dev, rows, cols);
            gemv_q8_0_soa_f16s_b1_with_rpp(
                dev,
                qs,
                scales,
                x,
                out,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                rpp,
                desired_cdim,
            );
            return;
        }
        if (cols >= 2048 || (dev.profile.plane_dim == 32 && cols >= 1024))
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
        {
            let desired_cdim = (dev.profile.plane_dim * 4).clamp(128, 256);
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
            unsafe {
                gemv_q8_0_soa_fullblk_quad_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        if cols >= 1024 && qs.len.is_multiple_of(4) && qs_row_stride_u32.is_multiple_of(4) {
            let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, 256, 4);
            unsafe {
                gemv_q8_0_soa_row_quad_vec4_b1_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cubes_x, cubes_y, 1),
                    CubeDim::new_1d(cube_dim),
                    qs.as_vec4_arg(),
                    scales.as_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    cubes_x,
                );
            }
            dev.record_launch();
            return;
        }
        let desired_cdim = if rows <= 512 { 128 } else { 256 };
        let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, desired_cdim, 4);
        unsafe {
            gemv_q8_0_soa_row_quad_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, cubes_y, 1),
                CubeDim::new_1d(cube_dim),
                qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                cubes_x,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemv_grid(dev, rows);
    unsafe {
        gemv_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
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
#[allow(clippy::too_many_arguments)]
pub fn gemv_q8_0_soa(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
    batch: usize,
) {
    gemv_q8_0_soa_strided(
        dev,
        qs,
        scales,
        x,
        out,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
        batch,
    );
}
#[cube]
pub(crate) fn q8_0_word_dot_f32(w: u32, xv: Vector<f32, Const<4>>) -> f32 {
    let b0 = sign_extend_i8(w & 0xFFu32);
    let b1 = sign_extend_i8((w >> 8u32) & 0xFFu32);
    let b2 = sign_extend_i8((w >> 16u32) & 0xFFu32);
    let b3 = sign_extend_i8(w >> 24u32);
    let d0 = fma(b0, xv.extract(0usize), b1 * xv.extract(1usize));
    let d1 = fma(b2, xv.extract(2usize), d0);
    fma(b3, xv.extract(3usize), d1)
}
