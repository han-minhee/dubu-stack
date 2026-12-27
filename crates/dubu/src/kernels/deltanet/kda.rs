use crate::kernels::backend::{Device, GpuBuffer};

use super::*;

/// Generic KDA (Kimi Delta Attention) recurrent step kernel for arbitrary `(d_k, d_v)` and `plane_dim`.
///
/// State layout: `ssm_state[h, j, i]` where `h in 0..n_heads`, `j in 0..d_v`, `i in 0..d_k`.
/// Exact math matches `fla.ops.kda.fused_recurrent_kda`:
/// - `q = q / sqrt(sum(q^2) + 1e-6) * q_scale`
/// - `k = k / sqrt(sum(k^2) + 1e-6)`
/// - `g_in[i] = f_raw[t, h, i] + dt_bias[h, i]`
/// - `gk[i] = if use_lower_bound { lower_bound * sigmoid(exp(a_log[h]) * g_in[i]) } else { -exp(a_log[h]) * softplus(g_in[i]) }`
/// - `S[j, i] *= exp(gk[i])`
/// - `delta[j] = sigmoid(b_raw[t, h]) * (v[t, h, j] - sum_i S[j, i] * k[i])`
/// - `S[j, i] += k[i] * delta[j]`
/// - `out[t, h, j] = sum_i S[j, i] * q[i]`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kda_recurrent_step_generic_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    f_raw: &[f32],
    b_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    q_scale: f32,
    lower_bound: f32,
    #[comptime] use_lower_bound: bool,
) {
    let h = CUBE_POS_X as usize;
    let j = UNIT_POS_X as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let nh = n_heads as usize;
    let batch_u = batch as usize;
    let state_base = h * dv * dk;
    let a_exp = f32::exp(a_log[h]);

    let mut sh_qk = Shared::<[f32]>::new_slice(512usize);
    let mut sh_d = Shared::<[f32]>::new_slice(256usize);

    for t in 0..batch_u {
        let qk_row = (t * nh + h) * dk;
        let v_row = (t * nh + h) * dv;
        let b_val = 1.0f32 / (1.0f32 + f32::exp(-b_raw[t * nh + h]));

        if j == 0usize {
            let mut q_ss = 0.0f32;
            let mut k_ss = 0.0f32;
            for i in 0..dk {
                let qv = q[qk_row + i];
                let kv = k[qk_row + i];
                q_ss += qv * qv;
                k_ss += kv * kv;
            }
            let q_inv = q_scale / f32::sqrt(q_ss + 1.0e-6_f32);
            let k_inv = 1.0f32 / f32::sqrt(k_ss + 1.0e-6_f32);
            for i in 0..dk {
                sh_qk[i] = q[qk_row + i] * q_inv;
                sh_qk[dk + i] = k[qk_row + i] * k_inv;
                let g_in = f_raw[qk_row + i] + dt_bias[h * dk + i];
                let gk = if use_lower_bound {
                    lower_bound / (1.0f32 + f32::exp(-(a_exp * g_in)))
                } else {
                    let sp = f32::max(g_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(g_in)));
                    -a_exp * sp
                };
                sh_d[i] = f32::exp(gk);
            }
        }
        sync_cube();

        if j < dv {
            let row_s = state_base + j * dk;
            let mut pred = 0.0f32;
            for i in 0..dk {
                let s_ij = ssm_state[row_s + i] * sh_d[i];
                pred += s_ij * sh_qk[dk + i];
                ssm_state[row_s + i] = s_ij;
            }
            let delta = b_val * (v[v_row + j] - pred);
            let mut y = 0.0f32;
            for i in 0..dk {
                let updated = ssm_state[row_s + i] + sh_qk[dk + i] * delta;
                ssm_state[row_s + i] = updated;
                y += updated * sh_qk[i];
            }
            out[v_row + j] = y;
        }
        sync_cube();
    }
}

/// Register-resident Wave32 KDA recurrence for `d_k == 128`, `d_v % 8 == 0`.
/// Grid: `(n_heads * (d_v / 8), 1, 1)`, CubeDim: `(32, 4, 1)` -> 4 Wave32 waves/WG,
/// 2 output rows `(j0, j1)` per wave, 4 key elements `(lane + 0/32/64/96)` per thread.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kda_recurrent_step_128_w32_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    f_raw: &[f32],
    b_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_v: u32,
    q_scale: f32,
    lower_bound: f32,
    #[comptime] use_lower_bound: bool,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nh = n_heads as usize;
    let n_tiles_v = dv / 8usize;
    let h = tile_id / n_tiles_v;
    let j0 = (tile_id % n_tiles_v) * 8usize + wave * 2usize;
    let j1 = j0 + 1usize;
    let batch_u = batch as usize;

    let a_exp = f32::exp(a_log[h]);
    let db_base = h * 128usize;
    let db0 = dt_bias[db_base + lane];
    let db1 = dt_bias[db_base + lane + 32usize];
    let db2 = dt_bias[db_base + lane + 64usize];
    let db3 = dt_bias[db_base + lane + 96usize];

    let state_base = h * dv * 128usize;
    let p0 = state_base + j0 * 128usize;
    let p1 = state_base + j1 * 128usize;
    let mut sa0 = ssm_state[p0 + lane];
    let mut sa1 = ssm_state[p0 + lane + 32usize];
    let mut sa2 = ssm_state[p0 + lane + 64usize];
    let mut sa3 = ssm_state[p0 + lane + 96usize];
    let mut sb0 = ssm_state[p1 + lane];
    let mut sb1 = ssm_state[p1 + lane + 32usize];
    let mut sb2 = ssm_state[p1 + lane + 64usize];
    let mut sb3 = ssm_state[p1 + lane + 96usize];

    for t in 0..batch_u {
        let qk_row = (t * nh + h) * 128usize;
        let v_row = (t * nh + h) * dv;
        let b_val = 1.0f32 / (1.0f32 + f32::exp(-b_raw[t * nh + h]));

        let qr0 = q[qk_row + lane];
        let qr1 = q[qk_row + lane + 32usize];
        let qr2 = q[qk_row + lane + 64usize];
        let qr3 = q[qk_row + lane + 96usize];
        let kr0 = k[qk_row + lane];
        let kr1 = k[qk_row + lane + 32usize];
        let kr2 = k[qk_row + lane + 64usize];
        let kr3 = k[qk_row + lane + 96usize];

        let q_ss = plane_sum(fma(qr0, qr0, fma(qr1, qr1, fma(qr2, qr2, qr3 * qr3))));
        let k_ss = plane_sum(fma(kr0, kr0, fma(kr1, kr1, fma(kr2, kr2, kr3 * kr3))));
        let q_inv = q_scale / f32::sqrt(q_ss + 1.0e-6_f32);
        let k_inv = 1.0f32 / f32::sqrt(k_ss + 1.0e-6_f32);

        let q0 = qr0 * q_inv;
        let q1 = qr1 * q_inv;
        let q2 = qr2 * q_inv;
        let q3 = qr3 * q_inv;
        let k0 = kr0 * k_inv;
        let k1 = kr1 * k_inv;
        let k2 = kr2 * k_inv;
        let k3 = kr3 * k_inv;

        let g0 = f_raw[qk_row + lane] + db0;
        let g1 = f_raw[qk_row + lane + 32usize] + db1;
        let g2 = f_raw[qk_row + lane + 64usize] + db2;
        let g3 = f_raw[qk_row + lane + 96usize] + db3;

        let d0 = if use_lower_bound {
            f32::exp(lower_bound / (1.0f32 + f32::exp(-(a_exp * g0))))
        } else {
            f32::exp(-a_exp * (f32::max(g0, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(g0)))))
        };
        let d1 = if use_lower_bound {
            f32::exp(lower_bound / (1.0f32 + f32::exp(-(a_exp * g1))))
        } else {
            f32::exp(-a_exp * (f32::max(g1, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(g1)))))
        };
        let d2 = if use_lower_bound {
            f32::exp(lower_bound / (1.0f32 + f32::exp(-(a_exp * g2))))
        } else {
            f32::exp(-a_exp * (f32::max(g2, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(g2)))))
        };
        let d3 = if use_lower_bound {
            f32::exp(lower_bound / (1.0f32 + f32::exp(-(a_exp * g3))))
        } else {
            f32::exp(-a_exp * (f32::max(g3, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(g3)))))
        };

        sa0 *= d0;
        sa1 *= d1;
        sa2 *= d2;
        sa3 *= d3;
        sb0 *= d0;
        sb1 *= d1;
        sb2 *= d2;
        sb3 *= d3;

        let pred_a = plane_sum(fma(sa0, k0, fma(sa1, k1, fma(sa2, k2, sa3 * k3))));
        let pred_b = plane_sum(fma(sb0, k0, fma(sb1, k1, fma(sb2, k2, sb3 * k3))));
        let delta_a = b_val * (v[v_row + j0] - pred_a);
        let delta_b = b_val * (v[v_row + j1] - pred_b);

        sa0 = fma(k0, delta_a, sa0);
        sa1 = fma(k1, delta_a, sa1);
        sa2 = fma(k2, delta_a, sa2);
        sa3 = fma(k3, delta_a, sa3);
        sb0 = fma(k0, delta_b, sb0);
        sb1 = fma(k1, delta_b, sb1);
        sb2 = fma(k2, delta_b, sb2);
        sb3 = fma(k3, delta_b, sb3);

        let y_a = plane_sum(fma(sa0, q0, fma(sa1, q1, fma(sa2, q2, sa3 * q3))));
        let y_b = plane_sum(fma(sb0, q0, fma(sb1, q1, fma(sb2, q2, sb3 * q3))));
        if lane == 0usize {
            out[v_row + j0] = y_a;
            out[v_row + j1] = y_b;
        }
    }

    ssm_state[p0 + lane] = sa0;
    ssm_state[p0 + lane + 32usize] = sa1;
    ssm_state[p0 + lane + 64usize] = sa2;
    ssm_state[p0 + lane + 96usize] = sa3;
    ssm_state[p1 + lane] = sb0;
    ssm_state[p1 + lane + 32usize] = sb1;
    ssm_state[p1 + lane + 64usize] = sb2;
    ssm_state[p1 + lane + 96usize] = sb3;
}

/// Launch KDA (Kimi Delta Attention) recurrent step over `batch` tokens.
#[allow(clippy::too_many_arguments)]
pub fn kda_recurrent_step(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    f_raw: &GpuBuffer,
    b_raw: &GpuBuffer,
    a_log: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    use_lower_bound: bool,
    lower_bound: f32,
) {
    if batch == 0 || n_heads == 0 {
        return;
    }
    if d_k == 128 && d_v.is_multiple_of(8) && dev.has_fixed_plane_dim(32) {
        let tiles = n_heads * (d_v / 8);
        unsafe {
            kda_recurrent_step_128_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles as u32, 1, 1),
                CubeDim::new_2d(32, 4),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                f_raw.as_arg(),
                b_raw.as_arg(),
                a_log.as_arg(),
                dt_bias.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                n_heads as u32,
                d_v as u32,
                q_scale,
                lower_bound,
                use_lower_bound,
            );
        }
        dev.record_launch();
        return;
    }
    assert!(
        d_k <= 256 && d_v <= 256,
        "kda_recurrent_step generic kernel requires d_k,d_v <= 256 (got {d_k},{d_v})"
    );
    let cube_dim = dev.cube_dim_1d(d_v.max(1).min(256) as u32);
    unsafe {
        kda_recurrent_step_generic_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            f_raw.as_arg(),
            b_raw.as_arg(),
            a_log.as_arg(),
            dt_bias.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
            lower_bound,
            use_lower_bound,
        );
    }
    dev.record_launch();
}
