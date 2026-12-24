use super::super::*;
use super::{moe_ggml_row_dot, moe_ggml_row_dot_tile8, moe_load_iq_tables, moe_q5k_row_dot};
use crate::kernels::activation::tanh_safe;

// The fused tensor stores all gate rows followed by all up rows for each expert.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn inkling_gate_up_kernel(
    weights: &[u32],
    input: &[f32],
    indices: &[u32],
    act: &mut [f32],
    h: u32,
    d_ff: u32,
    k: u32,
    beta: f32,
    linear_beta: f32,
) {
    let row = (CUBE_POS_X as usize) * ((CUBE_DIM_X / PLANE_DIM) as usize) + PLANE_POS as usize;
    let slot = CUBE_POS_Y as usize;
    let token = CUBE_POS_Z as usize;
    let width = d_ff as usize;
    if row < width {
        let pick = token * k as usize + slot;
        let gate_row = indices[pick] as usize * (2usize * width) + row;
        let base = token * h as usize;
        let lane = UNIT_POS_PLANE as usize;
        let stride = PLANE_DIM as usize;
        let gate = plane_sum(moe_q5k_row_dot(
            weights, input, gate_row, base, h as usize, lane, stride,
        ));
        let up = plane_sum(moe_q5k_row_dot(
            weights,
            input,
            gate_row + width,
            base,
            h as usize,
            lane,
            stride,
        ));
        if lane == 0usize {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-gate));
            let linear = if linear_beta > 0.0f32 {
                linear_beta * tanh_safe(up / linear_beta)
            } else {
                up
            };
            act[pick * width + row] = beta * tanh_safe(gate / beta) * sig * linear;
        }
    }
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage1_ggml_raw_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
    top_idx: &[u32],
    out_act: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] act_mode: u32,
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

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let exp_row = exp_id * dff_u + row;
        let x_base = t * h_u;
        let mut g_raw = 0.0f32;
        if comptime!(act_mode == 0u32) {
            let g_p = moe_ggml_row_dot(
                &sh_tables, gate_raw, x, exp_row, x_base, h_u, lane, stride, gate_fmt,
            );
            g_raw = plane_sum(g_p);
        }
        let u_p = moe_ggml_row_dot(
            &sh_tables, up_raw, x, exp_row, x_base, h_u, lane, stride, up_fmt,
        );
        let u_raw = plane_sum(u_p);
        if lane == 0usize {
            if comptime!(act_mode == 1u32) {
                out_act[(t * ku + slot) * dff_u + row] =
                    crate::kernels::activation::relu_sqr_tanh_clamp_scalar(u_raw, clamp_limit);
            } else {
                let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
                let u_val = select(
                    clamp_limit > 0.0f32,
                    f32::clamp(u_raw, -clamp_limit, clamp_limit),
                    u_raw,
                );
                let silu = g_val / (1.0f32 + f32::exp(-g_val));
                out_act[(t * ku + slot) * dff_u + row] = silu * u_val;
            }
        }
    }
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage2_ggml_raw_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let mut acc = 0.0f32;
        for slot in 0..ku {
            let w_ex = top_w[t * ku + slot];
            if w_ex > 0.0f32 {
                let exp_id = top_idx[t * ku + slot] as usize;
                let exp_row = exp_id * h_u + row;
                let a_base = (t * ku + slot) * dff_u;
                let p = moe_ggml_row_dot(
                    &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
                );
                acc = fma(w_ex, plane_sum(p), acc);
            }
        }
        if lane == 0usize {
            out[t * h_u + row] = acc;
        }
    }
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage2_ggml_raw_split_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let idx = t * ku + slot;
        let w_ex = top_w[idx];
        let mut p = 0.0f32;
        if w_ex > 0.0f32 {
            let exp_id = top_idx[idx] as usize;
            let exp_row = exp_id * h_u + row;
            let a_base = idx * dff_u;
            p = moe_ggml_row_dot(
                &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
            );
        }
        let s = plane_sum(p);
        if lane == 0usize {
            slot_out[idx * h_u + row] = w_ex * s;
        }
    }
}
#[cube(launch_unchecked)]
pub(crate) fn moe_reduce_slots_kernel(
    slot_out: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    k_used: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let ku = k_used as usize;
        let mut acc = 0.0f32;
        for s in 0..ku {
            acc += slot_out[(t * ku + s) * h_u + d];
        }
        out[idx] = acc;
    }
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage1_ggml_raw_grouped_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act: &mut [f32],
    d_ff: u32,
    h: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] act_mode: u32,
    #[comptime] pad_tile: bool,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let dff_u = d_ff as usize;
    if row >= dff_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let exp_row = ex * dff_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let mut width = cnt;
        if comptime!(pad_tile) {
            width = 8usize;
        }
        // Fill the tail with valid rows so both inner dot loops have a fixed trip count.
        // Only the first cnt results are stored.
        let xb0 = (sorted_tok[m_base] as usize) * h_u;
        let xb1 = if cnt > 1usize {
            (sorted_tok[m_base + 1usize] as usize) * h_u
        } else {
            0usize
        };
        let xb2 = if cnt > 2usize {
            (sorted_tok[m_base + 2usize] as usize) * h_u
        } else {
            0usize
        };
        let xb3 = if cnt > 3usize {
            (sorted_tok[m_base + 3usize] as usize) * h_u
        } else {
            0usize
        };
        let xb4 = if cnt > 4usize {
            (sorted_tok[m_base + 4usize] as usize) * h_u
        } else {
            0usize
        };
        let xb5 = if cnt > 5usize {
            (sorted_tok[m_base + 5usize] as usize) * h_u
        } else {
            0usize
        };
        let xb6 = if cnt > 6usize {
            (sorted_tok[m_base + 6usize] as usize) * h_u
        } else {
            0usize
        };
        let xb7 = if cnt > 7usize {
            (sorted_tok[m_base + 7usize] as usize) * h_u
        } else {
            0usize
        };

        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut g4 = 0.0f32;
        let mut g5 = 0.0f32;
        let mut g6 = 0.0f32;
        let mut g7 = 0.0f32;
        if comptime!(act_mode == 0u32) {
            let (gp_lo, gp_hi) = moe_ggml_row_dot_tile8(
                &sh_tables, gate_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, width,
                h_u, lane, stride, gate_fmt,
            );
            g0 = plane_sum(gp_lo.extract(0usize));
            g1 = plane_sum(gp_lo.extract(1usize));
            g2 = plane_sum(gp_lo.extract(2usize));
            g3 = plane_sum(gp_lo.extract(3usize));
            g4 = plane_sum(gp_hi.extract(0usize));
            g5 = plane_sum(gp_hi.extract(1usize));
            g6 = plane_sum(gp_hi.extract(2usize));
            g7 = plane_sum(gp_hi.extract(3usize));
        }
        let (up_lo, up_hi) = moe_ggml_row_dot_tile8(
            &sh_tables, up_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, width, h_u,
            lane, stride, up_fmt,
        );

        let u0 = plane_sum(up_lo.extract(0usize));
        let u1 = plane_sum(up_lo.extract(1usize));
        let u2 = plane_sum(up_lo.extract(2usize));
        let u3 = plane_sum(up_lo.extract(3usize));
        let u4 = plane_sum(up_hi.extract(0usize));
        let u5 = plane_sum(up_hi.extract(1usize));
        let u6 = plane_sum(up_hi.extract(2usize));
        let u7 = plane_sum(up_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let u_raw = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        u0,
                        select(k == 1usize, u1, select(k == 2usize, u2, u3)),
                    ),
                    select(
                        k == 4usize,
                        u4,
                        select(k == 5usize, u5, select(k == 6usize, u6, u7)),
                    ),
                );
                if comptime!(act_mode == 1u32) {
                    grouped_act[(m_base + k) * dff_u + row] =
                        crate::kernels::activation::relu_sqr_tanh_clamp_scalar(u_raw, clamp_limit);
                } else {
                    let g_raw = select(
                        k < 4usize,
                        select(
                            k == 0usize,
                            g0,
                            select(k == 1usize, g1, select(k == 2usize, g2, g3)),
                        ),
                        select(
                            k == 4usize,
                            g4,
                            select(k == 5usize, g5, select(k == 6usize, g6, g7)),
                        ),
                    );
                    let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
                    let u_val = select(
                        clamp_limit > 0.0f32,
                        f32::clamp(u_raw, -clamp_limit, clamp_limit),
                        u_raw,
                    );
                    let silu = g_val / (1.0f32 + f32::exp(-g_val));
                    grouped_act[(m_base + k) * dff_u + row] = silu * u_val;
                }
            }
        }
        m_base += cnt;
    }
}
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_stage2_ggml_raw_grouped_kernel(
    tables: &[u32],
    down_raw: &[u32],
    grouped_act: &[f32],
    sorted_w: &[f32],
    expert_offsets: &[u32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    #[comptime] down_fmt: u32,
    #[comptime] pad_tile: bool,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let h_u = h as usize;
    if row >= h_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let exp_row = ex * h_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let mut width = cnt;
        if comptime!(pad_tile) {
            width = 8usize;
        }
        // Repeat a valid activation for unused lanes of the final tile.
        let mut last = 7usize;
        if comptime!(pad_tile) {
            last = cnt - 1usize;
        }
        let ab0 = m_base * dff_u;
        let ab1 = (m_base + usize::min(1usize, last)) * dff_u;
        let ab2 = (m_base + usize::min(2usize, last)) * dff_u;
        let ab3 = (m_base + usize::min(3usize, last)) * dff_u;
        let ab4 = (m_base + usize::min(4usize, last)) * dff_u;
        let ab5 = (m_base + usize::min(5usize, last)) * dff_u;
        let ab6 = (m_base + usize::min(6usize, last)) * dff_u;
        let ab7 = (m_base + usize::min(7usize, last)) * dff_u;

        let (p_lo, p_hi) = moe_ggml_row_dot_tile8(
            &sh_tables,
            down_raw,
            grouped_act,
            exp_row,
            ab0,
            ab1,
            ab2,
            ab3,
            ab4,
            ab5,
            ab6,
            ab7,
            width,
            dff_u,
            lane,
            stride,
            down_fmt,
        );

        let d0 = plane_sum(p_lo.extract(0usize));
        let d1 = plane_sum(p_lo.extract(1usize));
        let d2 = plane_sum(p_lo.extract(2usize));
        let d3 = plane_sum(p_lo.extract(3usize));
        let d4 = plane_sum(p_hi.extract(0usize));
        let d5 = plane_sum(p_hi.extract(1usize));
        let d6 = plane_sum(p_hi.extract(2usize));
        let d7 = plane_sum(p_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let d_val = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        d0,
                        select(k == 1usize, d1, select(k == 2usize, d2, d3)),
                    ),
                    select(
                        k == 4usize,
                        d4,
                        select(k == 5usize, d5, select(k == 6usize, d6, d7)),
                    ),
                );
                let sp = m_base + k;
                grouped_out[sp * h_u + row] = d_val * sorted_w[sp];
            }
        }
        m_base += cnt;
    }
}
