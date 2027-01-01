use super::*;

/// Single-pass Wave64 Grouped MoE Gate + Up + SwiGLU for `h == 2048` (`blocks_per_row == 64 == PLANE_DIM`).
/// Hoists Gate/Up weights once per `BM = 64` token chunk (eliminating 2x weight DRAM re-reads and skipping `moe_gather_q8_1`).
/// Grid: `(d_ff / 32, n_experts, 1)`, `CubeDim: (256, 1, 1)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn moe_grouped_gate_up_swiglu_h2048_w64_kernel(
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
pub(in super::super) fn moe_grouped_gate_up_swiglu_h2048_w32_kernel(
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
pub(in super::super) fn moe_grouped_down_d512_w64_kernel(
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
