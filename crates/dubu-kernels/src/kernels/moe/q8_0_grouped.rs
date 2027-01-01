use super::q8_0_direct::*;
use super::q8_0_wmma::*;

use super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::gemv::q8_0_q8_1_vec4_dot_acc;
use half::f16;

mod dispatch;
/// GPU bucket-sort of `(token, slot) -> expert_id` for `batch > 16` prefill (`n_experts <= 512`).
/// Single WG (`CubeDim::new_1d(256)`), atomic-free, deterministic order:
/// writes `expert_offsets[0..=n_experts]`, `sorted_tok[total_slots]`, `sorted_w[total_slots]`,
/// and `slot_to_sorted[total_slots]` for scatter-free reduction.
mod kernels_h2048;
pub use dispatch::moe_forward_q8_0_grouped;
pub use dispatch::moe_forward_q8_0_grouped_act;
pub use dispatch::moe_forward_q8_0_grouped_force_wmma;
pub use dispatch::moe_forward_q8_0_grouped_no_wmma;
pub(super) use kernels_h2048::moe_grouped_down_d512_w64_kernel;
pub(super) use kernels_h2048::moe_grouped_gate_up_swiglu_h2048_w32_kernel;
pub(super) use kernels_h2048::moe_grouped_gate_up_swiglu_h2048_w64_kernel;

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
