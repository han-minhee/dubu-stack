#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::ggml_raw::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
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
use crate::gemv::q8_0_q8_1_vec4_dot_acc;
use half::f16;

/// GPU bucket-sort of `(token, slot) -> expert_id` for `batch > 16` prefill (`n_experts <= 512`).
/// Single WG (`CubeDim::new_1d(256)`), atomic-free, deterministic order:
/// writes `expert_offsets[0..=n_experts]`, `sorted_tok[total_slots]`, `sorted_w[total_slots]`,
/// and `slot_to_sorted[total_slots]` for scatter-free reduction.
#[cube(launch_unchecked)]
#[allow(clippy::needless_range_loop)]
pub(super) fn moe_bucket_sort_kernel(
    top_idx: &[u32],
    top_w: &[f32],
    expert_offsets: &mut [u32],
    sorted_tok: &mut [u32],
    sorted_w: &mut [f32],
    slot_to_sorted: &mut [u32],
    total_slots: u32,
    n_experts: u32,
    k_used: u32,
) {
    let tid = UNIT_POS_X as usize;
    let n_exp = n_experts as usize;
    let total = total_slots as usize;
    let k_u = k_used as usize;

    let mut sh_counts = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_scan = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_idx = Shared::<[u32]>::new_slice(256usize);
    let mut sh_w = Shared::<[f32]>::new_slice(256usize);

    let mut c0 = 0u32;
    let mut c1 = 0u32;
    let e0 = tid;
    let e1 = tid + 256usize;
    let mut base = 0usize;
    while base < total {
        let rem = total - base;
        let chunk = if rem < 256usize { rem } else { 256usize };
        if tid < chunk {
            sh_idx[tid] = top_idx[base + tid];
        }
        sync_cube();
        for j in 0..chunk {
            let ex = sh_idx[j] as usize;
            if ex == e0 {
                c0 += 1u32;
            }
            if e1 < n_exp && ex == e1 {
                c1 += 1u32;
            }
        }
        sync_cube();
        base += 256usize;
    }
    if e0 < n_exp {
        sh_counts[e0] = c0;
    }
    if e1 < n_exp {
        sh_counts[e1] = c1;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_exp {
            sh_scan[ex] = acc;
            expert_offsets[ex] = acc;
            acc += sh_counts[ex];
        }
        expert_offsets[n_exp] = acc;
    }
    sync_cube();

    let mut cur0 = if e0 < n_exp {
        sh_scan[e0] as usize
    } else {
        0usize
    };
    let mut cur1 = if e1 < n_exp {
        sh_scan[e1] as usize
    } else {
        0usize
    };
    let mut base2 = 0usize;
    while base2 < total {
        let rem = total - base2;
        let chunk = if rem < 256usize { rem } else { 256usize };
        if tid < chunk {
            let slot = base2 + tid;
            sh_idx[tid] = top_idx[slot];
            sh_w[tid] = top_w[slot];
        }
        sync_cube();
        for j in 0..chunk {
            let ex = sh_idx[j] as usize;
            let slot = base2 + j;
            if ex == e0 && e0 < n_exp {
                let tok = (slot / k_u) as u32;
                sorted_tok[cur0] = tok;
                sorted_w[cur0] = sh_w[j];
                slot_to_sorted[slot] = cur0 as u32;
                cur0 += 1usize;
            }
            if e1 < n_exp && ex == e1 {
                let tok = (slot / k_u) as u32;
                sorted_tok[cur1] = tok;
                sorted_w[cur1] = sh_w[j];
                slot_to_sorted[slot] = cur1 as u32;
                cur1 += 1usize;
            }
        }
        sync_cube();
        base2 += 256usize;
    }
}

/// Gather Q8_1 activations indexed by `sorted_tok[0..total_slots]` into `grouped_x_qs` / `grouped_x_sc`.
#[cube(launch_unchecked)]
pub(super) fn moe_gather_q8_1_kernel(
    x_qs: &[u32],
    x_scales: &[f32],
    sorted_tok: &[u32],
    grouped_x_qs: &mut [u32],
    grouped_x_scales: &mut [f32],
    blocks_per_row: u32,
) {
    let slot_pos = CUBE_POS_X as usize;
    let bpr = blocks_per_row as usize;
    let tok = sorted_tok[slot_pos] as usize;
    let tid = UNIT_POS_X as usize;
    let qs_words = bpr * 8usize;

    let src_q = tok * qs_words;
    let dst_q = slot_pos * qs_words;
    let mut w = tid;
    while w < qs_words {
        grouped_x_qs[dst_q + w] = x_qs[src_q + w];
        w += CUBE_DIM_X as usize;
    }

    let src_s = tok * bpr;
    let dst_s = slot_pos * bpr;
    let mut b = tid;
    while b < bpr {
        grouped_x_scales[dst_s + b] = x_scales[src_s + b];
        b += CUBE_DIM_X as usize;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_accum_gu_group4(
    grouped_x_qs: &[Vector<u32, Const<4>>],
    grouped_x_scales: &[f32],
    qg_lo: Vector<u32, Const<4>>,
    qg_hi: Vector<u32, Const<4>>,
    dg: f32,
    qu_lo: Vector<u32, Const<4>>,
    qu_hi: Vector<u32, Const<4>>,
    du: f32,
    m_start: usize,
    rem_cnt: usize,
    blocks_per_row: usize,
    b: usize,
    acc_g: &mut Vector<f32, Const<4>>,
    acc_u: &mut Vector<f32, Const<4>>,
) {
    let qb = b * 2usize;
    #[unroll]
    for m in 0usize..4usize {
        if m < rem_cnt {
            let slot = m_start + m;
            let xv_base = slot * blocks_per_row * 2usize + qb;
            let xq_lo = grouped_x_qs[xv_base];
            let xq_hi = grouped_x_qs[xv_base + 1usize];
            let xd = grouped_x_scales[slot * blocks_per_row + b];
            let dot_g =
                q8_0_q8_1_vec4_dot_acc(qg_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qg_lo, xq_lo, 0i32));
            let dot_u =
                q8_0_q8_1_vec4_dot_acc(qu_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(qu_lo, xq_lo, 0i32));
            acc_g.insert(m, fma(dg * xd, f32::cast_from(dot_g), acc_g.extract(m)));
            acc_u.insert(m, fma(du * xd, f32::cast_from(dot_u), acc_u.extract(m)));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_reduce_store_gu_group4(
    acc_g: Vector<f32, Const<4>>,
    acc_u: Vector<f32, Const<4>>,
    sh_act: &mut Shared<[f32]>,
    m_off: usize,
    cnt: usize,
    off: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    #[unroll]
    for m in 0usize..4usize {
        let gm = m_off + m;
        if gm < cnt {
            let fg = plane_sum(acc_g.extract(m));
            let fu = plane_sum(acc_u.extract(m));
            if UNIT_POS_PLANE == 0u32 {
                sh_act[gm * 32usize + off] =
                    moe_act_val(fg, fu, situ_beta, situ_linear_beta, act_kind);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_accum_down_group4(
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    q_lo: Vector<u32, Const<4>>,
    q_hi: Vector<u32, Const<4>>,
    d: f32,
    m_start: usize,
    rem_cnt: usize,
    blk_per_row: usize,
    b: usize,
    acc: Vector<f32, Const<4>>,
) -> Vector<f32, Const<4>> {
    let mut out = acc;
    #[unroll]
    for m in 0usize..4usize {
        if m < rem_cnt {
            let act_blk = (m_start + m) * blk_per_row + b;
            let xq_lo = grouped_act_qs[act_blk * 2usize];
            let xq_hi = grouped_act_qs[act_blk * 2usize + 1usize];
            let xd = grouped_act_scales[act_blk];
            let dot =
                q8_0_q8_1_vec4_dot_acc(q_hi, xq_hi, q8_0_q8_1_vec4_dot_acc(q_lo, xq_lo, 0i32));
            out.insert(m, fma(d * xd, f32::cast_from(dot), out.extract(m)));
        }
    }
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_reduce_store_down_group4(
    acc: Vector<f32, Const<4>>,
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    m_base: usize,
    m_off: usize,
    cnt: usize,
    row: usize,
    h_u: usize,
    b_idx: usize,
) {
    #[unroll]
    for m in 0usize..4usize {
        let gm = m_off + m;
        if gm < cnt {
            let mut s = acc.extract(m);
            s += plane_shuffle_xor(s, 8u32);
            s += plane_shuffle_xor(s, 4u32);
            s += plane_shuffle_xor(s, 2u32);
            s += plane_shuffle_xor(s, 1u32);
            if row < h_u && b_idx == 0usize {
                let p_slot = m_base + gm;
                grouped_out[p_slot * h_u + row] = s * sorted_w[p_slot];
            }
        }
    }
}

/// Grouped MoE Gate + Up + SwiGLU `Q8_0 x Q8_1` (`BM = 16` sorted tokens reused per weight load).
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`. Skips empty experts immediately.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_gate_up_swiglu_q8_0_q8_1_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    grouped_x_qs: &[Vector<u32, Const<4>>],
    grouped_x_scales: &[f32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let d_ff_u = d_ff as usize;
    let h_u = h as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let blocks_per_row = h_u / 32usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(16usize * 32usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let mut off = plane_pos;
        while off < 32usize {
            let r = exp_row_base + off;

            let mut ag0 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au0 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag1 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au1 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag2 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au2 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut ag3 = Vector::<f32, Const<4>>::new(0.0f32);
            let mut au3 = Vector::<f32, Const<4>>::new(0.0f32);

            let mut b = lane;
            while b < blocks_per_row {
                let p = r * vec4s_stride + b * 2usize;
                let qg_lo = gate_qs[p];
                let qg_hi = gate_qs[p + 1usize];
                let dg = f32::cast_from(gate_scales[r * spr_f16 + b]);
                let qu_lo = up_qs[p];
                let qu_hi = up_qs[p + 1usize];
                let du = f32::cast_from(up_scales[r * spr_f16 + b]);

                moe_accum_gu_group4(
                    grouped_x_qs,
                    grouped_x_scales,
                    qg_lo,
                    qg_hi,
                    dg,
                    qu_lo,
                    qu_hi,
                    du,
                    m_base,
                    cnt,
                    blocks_per_row,
                    b,
                    &mut ag0,
                    &mut au0,
                );
                if cnt > 4usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 4usize,
                        cnt - 4usize,
                        blocks_per_row,
                        b,
                        &mut ag1,
                        &mut au1,
                    );
                }
                if cnt > 8usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 8usize,
                        cnt - 8usize,
                        blocks_per_row,
                        b,
                        &mut ag2,
                        &mut au2,
                    );
                }
                if cnt > 12usize {
                    moe_accum_gu_group4(
                        grouped_x_qs,
                        grouped_x_scales,
                        qg_lo,
                        qg_hi,
                        dg,
                        qu_lo,
                        qu_hi,
                        du,
                        m_base + 12usize,
                        cnt - 12usize,
                        blocks_per_row,
                        b,
                        &mut ag3,
                        &mut au3,
                    );
                }
                b += stride;
            }

            moe_reduce_store_gu_group4(
                ag0,
                au0,
                &mut sh_act,
                0usize,
                cnt,
                off,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
            if cnt > 4usize {
                moe_reduce_store_gu_group4(
                    ag1,
                    au1,
                    &mut sh_act,
                    4usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            if cnt > 8usize {
                moe_reduce_store_gu_group4(
                    ag2,
                    au2,
                    &mut sh_act,
                    8usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            if cnt > 12usize {
                moe_reduce_store_gu_group4(
                    ag3,
                    au3,
                    &mut sh_act,
                    12usize,
                    cnt,
                    off,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
            off += n_planes;
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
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
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += n_planes;
        }
        sync_cube();
        m_base += 16usize;
    }
}

/// Grouped MoE Down projection + weight multiply (`BM = 16` sorted tokens reused per weight load).
/// Grid: `(h.div_ceil(16), n_experts, 1)`, `CubeDim: (256, 1, 1)` (4 waves * 4 rows for `d_ff == 512`, or 1 row/wave fallback).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_down_q8_0_q8_1_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let h_u = h as usize;
    let blk_per_row = (d_ff as usize) / 32usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let row = tile_y * 16usize + wave * rows_per_wave + sub_row;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 16usize { 16usize } else { rem };

        let mut acc0 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc1 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc2 = Vector::<f32, Const<4>>::new(0.0f32);
        let mut acc3 = Vector::<f32, Const<4>>::new(0.0f32);
        if row < h_u {
            let exp_row = ex * h_u + row;
            let mut b = b_idx;
            while b < blk_per_row {
                let p = exp_row * vec4s_stride + b * 2usize;
                let q_lo = down_qs[p];
                let q_hi = down_qs[p + 1usize];
                let d = f32::cast_from(down_scales[exp_row * spr_f16 + b]);

                acc0 = moe_accum_down_group4(
                    grouped_act_qs,
                    grouped_act_scales,
                    q_lo,
                    q_hi,
                    d,
                    m_base,
                    cnt,
                    blk_per_row,
                    b,
                    acc0,
                );
                if cnt > 4usize {
                    acc1 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 4usize,
                        cnt - 4usize,
                        blk_per_row,
                        b,
                        acc1,
                    );
                }
                if cnt > 8usize {
                    acc2 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 8usize,
                        cnt - 8usize,
                        blk_per_row,
                        b,
                        acc2,
                    );
                }
                if cnt > 12usize {
                    acc3 = moe_accum_down_group4(
                        grouped_act_qs,
                        grouped_act_scales,
                        q_lo,
                        q_hi,
                        d,
                        m_base + 12usize,
                        cnt - 12usize,
                        blk_per_row,
                        b,
                        acc3,
                    );
                }
                b += 16usize;
            }
        }

        moe_reduce_store_down_group4(
            acc0,
            sorted_w,
            grouped_out,
            m_base,
            0usize,
            cnt,
            row,
            h_u,
            b_idx,
        );
        if cnt > 4usize {
            moe_reduce_store_down_group4(
                acc1,
                sorted_w,
                grouped_out,
                m_base,
                4usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        if cnt > 8usize {
            moe_reduce_store_down_group4(
                acc2,
                sorted_w,
                grouped_out,
                m_base,
                8usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        if cnt > 12usize {
            moe_reduce_store_down_group4(
                acc3,
                sorted_w,
                grouped_out,
                m_base,
                12usize,
                cnt,
                row,
                h_u,
                b_idx,
            );
        }
        m_base += 16usize;
    }
}

/// Single-pass Wave64 Grouped MoE Gate + Up + SwiGLU for `h == 2048` (`blocks_per_row == 64 == PLANE_DIM`).
/// Hoists Gate/Up weights once per `BM = 64` token chunk (eliminating 2x weight DRAM re-reads and skipping `moe_gather_q8_1`).
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_gate_up_swiglu_h2048_w64_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_ff_u = d_ff as usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;
    let h_blocks = (h as usize) / 32usize;

    let mut sh_act = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(64usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 64usize { 64usize } else { rem };

        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        for iter in 0..4usize {
            let off0 = iter * 8usize + plane_pos * 2usize;
            let off1 = off0 + 1usize;
            let r0 = exp_row_base + off0;
            let r1 = exp_row_base + off1;

            let p0 = r0 * vec4s_stride + lane * 2usize;
            let qg0_lo = gate_qs[p0];
            let qg0_hi = gate_qs[p0 + 1usize];
            let dg0 = f32::cast_from(gate_scales[r0 * spr_f16 + lane]);
            let qu0_lo = up_qs[p0];
            let qu0_hi = up_qs[p0 + 1usize];
            let du0 = f32::cast_from(up_scales[r0 * spr_f16 + lane]);

            let p1 = r1 * vec4s_stride + lane * 2usize;
            let qg1_lo = gate_qs[p1];
            let qg1_hi = gate_qs[p1 + 1usize];
            let dg1 = f32::cast_from(gate_scales[r1 * spr_f16 + lane]);
            let qu1_lo = up_qs[p1];
            let qu1_hi = up_qs[p1 + 1usize];
            let du1 = f32::cast_from(up_scales[r1 * spr_f16 + lane]);

            for m in 0..cnt {
                let tok = sh_tok[m] as usize;
                let x_blk = tok * h_blocks + lane;
                let xq_lo = x_qs[x_blk * 2usize];
                let xq_hi = x_qs[x_blk * 2usize + 1usize];
                let xd = x_scales[x_blk];

                let d_g0 = q8_0_q8_1_vec4_dot_acc(
                    qg0_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_lo, xq_lo, 0i32),
                );
                let d_u0 = q8_0_q8_1_vec4_dot_acc(
                    qu0_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_lo, xq_lo, 0i32),
                );
                let d_g1 = q8_0_q8_1_vec4_dot_acc(
                    qg1_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_lo, xq_lo, 0i32),
                );
                let d_u1 = q8_0_q8_1_vec4_dot_acc(
                    qu1_hi,
                    xq_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_lo, xq_lo, 0i32),
                );

                let tg0 = plane_sum(dg0 * xd * f32::cast_from(d_g0));
                let tu0 = plane_sum(du0 * xd * f32::cast_from(d_u0));
                let tg1 = plane_sum(dg1 * xd * f32::cast_from(d_g1));
                let tu1 = plane_sum(du1 * xd * f32::cast_from(d_u1));

                if lane == 0usize {
                    sh_act[m * 32usize + off0] =
                        moe_act_val(tg0, tu0, situ_beta, situ_linear_beta, act_kind);
                    sh_act[m * 32usize + off1] =
                        moe_act_val(tg1, tu1, situ_beta, situ_linear_beta, act_kind);
                }
            }
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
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
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += 4usize;
        }
        sync_cube();
        m_base += 64usize;
    }
}

/// Single-pass Wave32 Grouped MoE Gate + Up + SwiGLU for `h == 2048` (`64` Q8 blocks = `2 * PLANE_DIM`).
/// Each of 32 lanes reads 2 blocks (`lane * 2`, `lane * 2 + 1`), hoisting 2 output rows per wave per iter
/// (`8` waves * `2` rows * `2` iters = `32` rows/WG), streaming up to 64 tokens per pass directly from `x_qs`.
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_gate_up_swiglu_h2048_w32_kernel(
    gate_qs: &[Vector<u32, Const<4>>],
    gate_scales: &[f16],
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act_qs: &mut [u32],
    grouped_act_scales: &mut [f32],
    d_ff: u32,
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
    #[comptime] act_kind: u32,
) {
    let blk = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let plane_pos = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let d_ff_u = d_ff as usize;
    let blocks_ff = d_ff_u / 32usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let exp_row_base = ex * d_ff_u + blk * 32usize;
    let h_blocks = (h as usize) / 32usize;
    let b0 = lane * 2usize;
    let b1 = b0 + 1usize;

    let mut sh_act = Shared::<[f32]>::new_slice(64usize * 32usize);
    let mut sh_tok = Shared::<[u32]>::new_slice(64usize);

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 64usize { 64usize } else { rem };

        if tid < cnt {
            sh_tok[tid] = sorted_tok[m_base + tid];
        }
        sync_cube();

        for iter in 0..2usize {
            let off0 = iter * 16usize + plane_pos * 2usize;
            let off1 = off0 + 1usize;
            let r0 = exp_row_base + off0;
            let r1 = exp_row_base + off1;

            let p0 = r0 * vec4s_stride + b0 * 2usize;
            let qg0_0_lo = gate_qs[p0];
            let qg0_0_hi = gate_qs[p0 + 1usize];
            let qg0_1_lo = gate_qs[p0 + 2usize];
            let qg0_1_hi = gate_qs[p0 + 3usize];
            let dg0_0 = f32::cast_from(gate_scales[r0 * spr_f16 + b0]);
            let dg0_1 = f32::cast_from(gate_scales[r0 * spr_f16 + b1]);

            let qu0_0_lo = up_qs[p0];
            let qu0_0_hi = up_qs[p0 + 1usize];
            let qu0_1_lo = up_qs[p0 + 2usize];
            let qu0_1_hi = up_qs[p0 + 3usize];
            let du0_0 = f32::cast_from(up_scales[r0 * spr_f16 + b0]);
            let du0_1 = f32::cast_from(up_scales[r0 * spr_f16 + b1]);

            let p1 = r1 * vec4s_stride + b0 * 2usize;
            let qg1_0_lo = gate_qs[p1];
            let qg1_0_hi = gate_qs[p1 + 1usize];
            let qg1_1_lo = gate_qs[p1 + 2usize];
            let qg1_1_hi = gate_qs[p1 + 3usize];
            let dg1_0 = f32::cast_from(gate_scales[r1 * spr_f16 + b0]);
            let dg1_1 = f32::cast_from(gate_scales[r1 * spr_f16 + b1]);

            let qu1_0_lo = up_qs[p1];
            let qu1_0_hi = up_qs[p1 + 1usize];
            let qu1_1_lo = up_qs[p1 + 2usize];
            let qu1_1_hi = up_qs[p1 + 3usize];
            let du1_0 = f32::cast_from(up_scales[r1 * spr_f16 + b0]);
            let du1_1 = f32::cast_from(up_scales[r1 * spr_f16 + b1]);

            for m in 0..cnt {
                let tok = sh_tok[m] as usize;
                let x_blk0 = tok * h_blocks + b0;
                let x_blk1 = x_blk0 + 1usize;
                let xq0_lo = x_qs[x_blk0 * 2usize];
                let xq0_hi = x_qs[x_blk0 * 2usize + 1usize];
                let xd0 = x_scales[x_blk0];
                let xq1_lo = x_qs[x_blk1 * 2usize];
                let xq1_hi = x_qs[x_blk1 * 2usize + 1usize];
                let xd1 = x_scales[x_blk1];

                let dg0_d0 = q8_0_q8_1_vec4_dot_acc(
                    qg0_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_0_lo, xq0_lo, 0i32),
                );
                let dg0_d1 = q8_0_q8_1_vec4_dot_acc(
                    qg0_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qg0_1_lo, xq1_lo, 0i32),
                );
                let du0_d0 = q8_0_q8_1_vec4_dot_acc(
                    qu0_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_0_lo, xq0_lo, 0i32),
                );
                let du0_d1 = q8_0_q8_1_vec4_dot_acc(
                    qu0_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qu0_1_lo, xq1_lo, 0i32),
                );

                let dg1_d0 = q8_0_q8_1_vec4_dot_acc(
                    qg1_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_0_lo, xq0_lo, 0i32),
                );
                let dg1_d1 = q8_0_q8_1_vec4_dot_acc(
                    qg1_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qg1_1_lo, xq1_lo, 0i32),
                );
                let du1_d0 = q8_0_q8_1_vec4_dot_acc(
                    qu1_0_hi,
                    xq0_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_0_lo, xq0_lo, 0i32),
                );
                let du1_d1 = q8_0_q8_1_vec4_dot_acc(
                    qu1_1_hi,
                    xq1_hi,
                    q8_0_q8_1_vec4_dot_acc(qu1_1_lo, xq1_lo, 0i32),
                );

                let tg0 = plane_sum(fma(
                    dg0_0 * xd0,
                    f32::cast_from(dg0_d0),
                    dg0_1 * xd1 * f32::cast_from(dg0_d1),
                ));
                let tu0 = plane_sum(fma(
                    du0_0 * xd0,
                    f32::cast_from(du0_d0),
                    du0_1 * xd1 * f32::cast_from(du0_d1),
                ));
                let tg1 = plane_sum(fma(
                    dg1_0 * xd0,
                    f32::cast_from(dg1_d0),
                    dg1_1 * xd1 * f32::cast_from(dg1_d1),
                ));
                let tu1 = plane_sum(fma(
                    du1_0 * xd0,
                    f32::cast_from(du1_d0),
                    du1_1 * xd1 * f32::cast_from(du1_d1),
                ));

                if lane == 0usize {
                    sh_act[m * 32usize + off0] =
                        moe_act_val(tg0, tu0, situ_beta, situ_linear_beta, act_kind);
                    sh_act[m * 32usize + off1] =
                        moe_act_val(tg1, tu1, situ_beta, situ_linear_beta, act_kind);
                }
            }
        }
        sync_cube();

        let mut m = plane_pos;
        while m < cnt {
            let idx = select(lane < 8usize, lane, 0usize);
            let base4 = m * 32usize + idx * 4usize;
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
                let out_blk = (m_base + m) * blocks_ff + blk;
                let d = amax / 127.0f32;
                let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                if lane == 0usize {
                    grouped_act_scales[out_blk] = d;
                }
                let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
                let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
                let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                grouped_act_qs[out_blk * 8usize + lane] = packed;
            }
            m += 8usize;
        }
        sync_cube();
        m_base += 64usize;
    }
}

/// Single-pass Wave64/Wave32 Grouped MoE Down projection for `d_ff == 512` (`16` Q8 blocks).
/// Hoists all 4 weight rows once before streaming through `start..end` (`4` output rows/thread, `64` rows/WG).
/// Grid: `(h / 64, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_grouped_down_d512_w64_kernel(
    down_qs: &[Vector<u32, Const<4>>],
    down_scales: &[f16],
    grouped_act_qs: &[Vector<u32, Const<4>>],
    grouped_act_scales: &[f32],
    expert_offsets: &[u32],
    sorted_w: &[f32],
    grouped_out: &mut [f32],
    h: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let tile_y = CUBE_POS_X as usize;
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }

    let h_u = h as usize;
    let lane = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let sub_rows_per_wave = (PLANE_DIM as usize) / 16usize;
    let sub_row = lane / 16usize;
    let b_idx = lane % 16usize;
    let base_row = tile_y * 64usize + wave * (sub_rows_per_wave * 4usize) + sub_row * 4usize;
    let vec4s_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let er0 = ex * h_u + base_row;
    let er1 = er0 + 1usize;
    let er2 = er0 + 2usize;
    let er3 = er0 + 3usize;

    let p0 = er0 * vec4s_stride + b_idx * 2usize;
    let q0_lo = down_qs[p0];
    let q0_hi = down_qs[p0 + 1usize];
    let d0 = f32::cast_from(down_scales[er0 * spr_f16 + b_idx]);

    let p1 = er1 * vec4s_stride + b_idx * 2usize;
    let q1_lo = down_qs[p1];
    let q1_hi = down_qs[p1 + 1usize];
    let d1 = f32::cast_from(down_scales[er1 * spr_f16 + b_idx]);

    let p2 = er2 * vec4s_stride + b_idx * 2usize;
    let q2_lo = down_qs[p2];
    let q2_hi = down_qs[p2 + 1usize];
    let d2 = f32::cast_from(down_scales[er2 * spr_f16 + b_idx]);

    let p3 = er3 * vec4s_stride + b_idx * 2usize;
    let q3_lo = down_qs[p3];
    let q3_hi = down_qs[p3 + 1usize];
    let d3 = f32::cast_from(down_scales[er3 * spr_f16 + b_idx]);

    let mut m = start;
    while m < end {
        let act_blk = m * 16usize + b_idx;
        let xq_lo = grouped_act_qs[act_blk * 2usize];
        let xq_hi = grouped_act_qs[act_blk * 2usize + 1usize];
        let xd = grouped_act_scales[act_blk];
        let sw = sorted_w[m];

        let mut s0 = d0
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q0_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q0_lo, xq_lo, 0i32),
            ));
        let mut s1 = d1
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q1_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q1_lo, xq_lo, 0i32),
            ));
        let mut s2 = d2
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q2_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q2_lo, xq_lo, 0i32),
            ));
        let mut s3 = d3
            * xd
            * f32::cast_from(q8_0_q8_1_vec4_dot_acc(
                q3_hi,
                xq_hi,
                q8_0_q8_1_vec4_dot_acc(q3_lo, xq_lo, 0i32),
            ));

        s0 += plane_shuffle_xor(s0, 8u32);
        s0 += plane_shuffle_xor(s0, 4u32);
        s0 += plane_shuffle_xor(s0, 2u32);
        s0 += plane_shuffle_xor(s0, 1u32);

        s1 += plane_shuffle_xor(s1, 8u32);
        s1 += plane_shuffle_xor(s1, 4u32);
        s1 += plane_shuffle_xor(s1, 2u32);
        s1 += plane_shuffle_xor(s1, 1u32);

        s2 += plane_shuffle_xor(s2, 8u32);
        s2 += plane_shuffle_xor(s2, 4u32);
        s2 += plane_shuffle_xor(s2, 2u32);
        s2 += plane_shuffle_xor(s2, 1u32);

        s3 += plane_shuffle_xor(s3, 8u32);
        s3 += plane_shuffle_xor(s3, 4u32);
        s3 += plane_shuffle_xor(s3, 2u32);
        s3 += plane_shuffle_xor(s3, 1u32);

        if b_idx == 0usize {
            let out_base = m * h_u + base_row;
            grouped_out[out_base] = s0 * sw;
            grouped_out[out_base + 1usize] = s1 * sw;
            grouped_out[out_base + 2usize] = s2 * sw;
            grouped_out[out_base + 3usize] = s3 * sw;
        }
        m += 1usize;
    }
}

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward + optional shared expert.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped(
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
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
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
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        0,
        0.0,
        0.0,
    );
}

/// Bucket-sorted grouped prefill (`batch > 16`) GPU Q8_0 x Q8_1 MoE forward with configurable activation (`0`=SwiGLU, `2`=SiTU).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_act(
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
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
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
    moe_forward_q8_0_grouped_impl(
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
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        should_use_wmma_grouped_moe(dev, batch, n_experts, k_used),
        act_kind,
        situ_beta,
        situ_linear_beta,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_no_wmma(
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
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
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
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        false,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_grouped_force_wmma(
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
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
) {
    moe_forward_q8_0_grouped_impl(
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
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_x_qs,
        grouped_x_scales,
        grouped_act_qs,
        grouped_act_scales,
        grouped_out,
        shared_out,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        down_qs_row_stride_u32,
        down_scales_per_row_u32,
        true,
        0,
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_forward_q8_0_grouped_impl(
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
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_x_qs: &GpuBuffer,
    grouped_x_scales: &GpuBuffer,
    grouped_act_qs: &GpuBuffer,
    grouped_act_scales: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    down_qs_row_stride_u32: usize,
    down_scales_per_row_u32: usize,
    enable_wmma: bool,
    act_kind: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
) {
    let total_slots = batch * k_used;
    unsafe {
        moe_bucket_sort_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            top_w.as_arg(),
            expert_offsets.as_arg(),
            sorted_tok.as_arg(),
            sorted_w.as_arg(),
            slot_to_sorted.as_arg(),
            total_slots as u32,
            n_experts as u32,
            k_used as u32,
        );
    }
    dev.record_launch();

    let use_h2048_fast = h == 2048
        && d_ff.is_multiple_of(32)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && x_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_d512_fast = d_ff == 512
        && h.is_multiple_of(64)
        && (dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    let use_wmma_w32 = dev.profile.plane_dim == 32
        && dev.supports_cmma_f16_f32
        && enable_wmma
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_qs.len.is_multiple_of(4)
        && gate_qs.len.is_multiple_of(4)
        && up_qs.len.is_multiple_of(4)
        && gu_qs_row_stride_u32.is_multiple_of(4);
    let use_wmma_down_w32 = use_wmma_w32
        && h.is_multiple_of(64)
        && down_qs.len.is_multiple_of(4)
        && grouped_act_qs.len.is_multiple_of(4)
        && down_qs_row_stride_u32.is_multiple_of(4);

    if !use_h2048_fast && !use_wmma_w32 {
        let blocks_h = (h / 32) as u32;
        unsafe {
            moe_gather_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_slots as u32, 1, 1),
                CubeDim::new_1d(256),
                x_qs.as_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                grouped_x_qs.as_arg(),
                grouped_x_scales.as_arg(),
                blocks_h,
            );
        }
        dev.record_launch();
    }

    let blocks_ff = (d_ff / 32) as u32;
    if use_wmma_w32 && h.is_multiple_of(64) {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_wmma_w32 {
        unsafe {
            moe_grouped_gate_up_swiglu_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(128),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                x_qs.as_vec4_arg(),
                x_scales.as_arg(),
                sorted_tok.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    } else if use_h2048_fast {
        if dev.profile.plane_dim == 32 {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w32_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        } else {
            unsafe {
                moe_grouped_gate_up_swiglu_h2048_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(blocks_ff, n_experts as u32, 1),
                    CubeDim::new_1d(256),
                    gate_qs.as_vec4_arg(),
                    gate_scales.as_f16_arg(),
                    up_qs.as_vec4_arg(),
                    up_scales.as_f16_arg(),
                    x_qs.as_vec4_arg(),
                    x_scales.as_arg(),
                    sorted_tok.as_arg(),
                    expert_offsets.as_arg(),
                    grouped_act_qs.as_arg(),
                    grouped_act_scales.as_arg(),
                    d_ff as u32,
                    h as u32,
                    gu_qs_row_stride_u32 as u32,
                    gu_scales_per_row_u32 as u32,
                    situ_beta,
                    situ_linear_beta,
                    act_kind,
                );
            }
        }
    } else {
        unsafe {
            moe_grouped_gate_up_swiglu_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(blocks_ff, n_experts as u32, 1),
                CubeDim::new_1d(256),
                gate_qs.as_vec4_arg(),
                gate_scales.as_f16_arg(),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                grouped_x_qs.as_vec4_arg(),
                grouped_x_scales.as_arg(),
                expert_offsets.as_arg(),
                grouped_act_qs.as_arg(),
                grouped_act_scales.as_arg(),
                d_ff as u32,
                h as u32,
                gu_qs_row_stride_u32 as u32,
                gu_scales_per_row_u32 as u32,
                situ_beta,
                situ_linear_beta,
                act_kind,
            );
        }
    }
    dev.record_launch();

    if use_wmma_down_w32 && d_ff.is_multiple_of(64) {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_bk64_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_wmma_down_w32 {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_wmma_f16_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(128),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else if use_d512_fast {
        let h_tiles64 = (h / 64) as u32;
        unsafe {
            moe_grouped_down_d512_w64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles64, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    } else {
        let h_tiles = h.div_ceil(16) as u32;
        unsafe {
            moe_grouped_down_q8_0_q8_1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h_tiles, n_experts as u32, 1),
                CubeDim::new_1d(256),
                down_qs.as_vec4_arg(),
                down_scales.as_f16_arg(),
                grouped_act_qs.as_vec4_arg(),
                grouped_act_scales.as_arg(),
                expert_offsets.as_arg(),
                sorted_w.as_arg(),
                grouped_out.as_arg(),
                h as u32,
                d_ff as u32,
                down_qs_row_stride_u32 as u32,
                down_scales_per_row_u32 as u32,
            );
        }
    }
    dev.record_launch();

    let (has_shared, sh_out, sh_gate) = match shared_out {
        Some((so, sg)) => (true, so, sg),
        None => (false, out, out),
    };
    let cubes = (batch * h).div_ceil(256) as u32;
    unsafe {
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out.as_arg(),
            sh_gate.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
}
