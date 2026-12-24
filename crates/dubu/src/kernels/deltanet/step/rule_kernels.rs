use super::super::*;

/// Gated DeltaNet recurrence across `batch` steps on GPU:
/// Generic fallback for arbitrary `(d_k, d_v)`. Internal `ssm_state` layout is `[n_v_heads, d_v, d_k]`
/// (`state_base + j * dk + i`, contiguous along `d_k`) so Wave64 lanes access coalesced memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let j = UNIT_POS_X as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let kh = vh % nkh;
    let nvh = n_v_heads as usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;
    let state_base = vh * dk * dv;

    for t in 0..batch_u {
        let r = roff + t;
        let q_row = (r * nkh + kh) * dk;
        let k_row = (r * nkh + kh) * dk;
        let v_row = (r * nvh + vh) * dv;
        let g_val = f32::exp(g[r * nvh + vh]);
        let b_val = beta[r * nvh + vh];

        if j < dv {
            let row_s = state_base + j * dk;
            let mut pred = 0.0f32;
            for i in 0..dk {
                let s_ij = ssm_state[row_s + i] * g_val;
                pred += s_ij * k[k_row + i];
                ssm_state[row_s + i] = s_ij;
            }
            let delta = b_val * (v[v_row + j] - pred);

            let mut y = 0.0f32;
            for i in 0..dk {
                let updated = ssm_state[row_s + i] + k[k_row + i] * delta;
                ssm_state[row_s + i] = updated;
                y += updated * (q[q_row + i] * q_scale);
            }
            out[v_row + j] = y;
        }
        sync_cube();
    }
}
/// Register-resident Wave64 Gated DeltaNet recurrence for `d_k == 128` (`d_v % 8 == 0`).
/// Grid: `(n_v_heads * (d_v / 8), 1, 1)`, CubeDim: `(64, 4, 1)` -> 4 Wave64 waves/WG,
/// 2 output columns `j0, j1` per wave, 2 key floats `(lane, lane + 64)` per thread held
/// in registers across the entire `batch` loop with zero `sync_cube()` barriers and hardware
/// `plane_sum` reductions.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_offset: u32,
    ba_stride: u32,
    #[comptime] fused_gates: bool,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 8usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 8usize + wave * 2usize;
    let j1 = j0 + 1usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let state_base = vh * 128usize * dv;
    let p0 = state_base + j0 * 128usize;
    let p1 = state_base + j1 * 128usize;
    let mut s0_a = ssm_state[p0 + lane];
    let mut s1_a = ssm_state[p0 + lane + 64usize];
    let mut s0_b = ssm_state[p1 + lane];
    let mut s1_b = ssm_state[p1 + lane + 64usize];

    let ba_off = ba_offset as usize;
    let ba_str = ba_stride as usize;
    for t in 0..batch_u {
        let r = roff + t;
        let q_row = (r * nkh + kh) * 128usize;
        let k_row = (r * nkh + kh) * 128usize;
        let v_row = (r * nvh + vh) * dv;

        let b_val = if fused_gates {
            let b_raw = beta_in[r * ba_str + ba_off + vh];
            1.0f32 / (1.0f32 + f32::exp(-b_raw))
        } else {
            beta_in[r * nvh + vh]
        };
        let g_val = if fused_gates {
            let a_raw = beta_in[r * ba_str + ba_off + nvh + vh];
            let a_in = a_raw + g_or_dt[vh];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            f32::exp(sp * ssm_a[vh])
        } else {
            f32::exp(g_or_dt[r * nvh + vh])
        };

        let k0 = k[k_row + lane];
        let k1 = k[k_row + lane + 64usize];
        let q0 = q[q_row + lane] * q_scale;
        let q1 = q[q_row + lane + 64usize] * q_scale;

        s0_a *= g_val;
        s1_a *= g_val;
        s0_b *= g_val;
        s1_b *= g_val;

        let pred_a = plane_sum(fma(s0_a, k0, s1_a * k1));
        let pred_b = plane_sum(fma(s0_b, k0, s1_b * k1));
        let delta_a = b_val * (v[v_row + j0] - pred_a);
        let delta_b = b_val * (v[v_row + j1] - pred_b);

        s0_a = fma(k0, delta_a, s0_a);
        s1_a = fma(k1, delta_a, s1_a);
        s0_b = fma(k0, delta_b, s0_b);
        s1_b = fma(k1, delta_b, s1_b);

        let y_a = plane_sum(fma(s0_a, q0, s1_a * q1));
        let y_b = plane_sum(fma(s0_b, q0, s1_b * q1));
        if lane == 0usize {
            out[v_row + j0] = y_a;
            out[v_row + j1] = y_b;
        }
    }

    ssm_state[p0 + lane] = s0_a;
    ssm_state[p0 + lane + 64usize] = s1_a;
    ssm_state[p1 + lane] = s0_b;
    ssm_state[p1 + lane + 64usize] = s1_b;
}
/// Higher-ILP Wave64 Gated DeltaNet recurrence for prefill (`d_k == 128`, `d_v % 16 == 0`) using precomputed `exp(g)`.
/// 4 output columns (`j0..j3`) per wave (`16` columns per WG) halve `q/k` loads and eliminate `exp/ln` inside the loop.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_4col_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    g_exp: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 16usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 16usize + wave * 4usize;
    let j1 = j0 + 1usize;
    let j2 = j0 + 2usize;
    let j3 = j0 + 3usize;
    let batch_u = batch as usize;

    let state_base = vh * 128usize * dv;
    let p0 = state_base + j0 * 128usize;
    let p1 = state_base + j1 * 128usize;
    let p2 = state_base + j2 * 128usize;
    let p3 = state_base + j3 * 128usize;
    let mut s0_a = ssm_state[p0 + lane];
    let mut s1_a = ssm_state[p0 + lane + 64usize];
    let mut s0_b = ssm_state[p1 + lane];
    let mut s1_b = ssm_state[p1 + lane + 64usize];
    let mut s0_c = ssm_state[p2 + lane];
    let mut s1_c = ssm_state[p2 + lane + 64usize];
    let mut s0_d = ssm_state[p3 + lane];
    let mut s1_d = ssm_state[p3 + lane + 64usize];

    for t in 0..batch_u {
        let qk_row = (t * nkh + kh) * 128usize;
        let v_row = (t * nvh + vh) * dv;
        let b_val = beta[t * nvh + vh];
        let g_val = g_exp[t * nvh + vh];

        let k0 = k[qk_row + lane];
        let k1 = k[qk_row + lane + 64usize];
        let q0 = q[qk_row + lane] * q_scale;
        let q1 = q[qk_row + lane + 64usize] * q_scale;

        s0_a *= g_val;
        s1_a *= g_val;
        s0_b *= g_val;
        s1_b *= g_val;
        s0_c *= g_val;
        s1_c *= g_val;
        s0_d *= g_val;
        s1_d *= g_val;

        let pred_a = plane_sum(fma(s0_a, k0, s1_a * k1));
        let pred_b = plane_sum(fma(s0_b, k0, s1_b * k1));
        let pred_c = plane_sum(fma(s0_c, k0, s1_c * k1));
        let pred_d = plane_sum(fma(s0_d, k0, s1_d * k1));

        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);
        let dc = b_val * (v[v_row + j2] - pred_c);
        let dd = b_val * (v[v_row + j3] - pred_d);

        s0_a = fma(k0, da, s0_a);
        s1_a = fma(k1, da, s1_a);
        s0_b = fma(k0, db, s0_b);
        s1_b = fma(k1, db, s1_b);
        s0_c = fma(k0, dc, s0_c);
        s1_c = fma(k1, dc, s1_c);
        s0_d = fma(k0, dd, s0_d);
        s1_d = fma(k1, dd, s1_d);

        let ya = plane_sum(fma(s0_a, q0, s1_a * q1));
        let yb = plane_sum(fma(s0_b, q0, s1_b * q1));
        let yc = plane_sum(fma(s0_c, q0, s1_c * q1));
        let yd = plane_sum(fma(s0_d, q0, s1_d * q1));
        if lane == 0usize {
            out[v_row + j0] = ya;
            out[v_row + j1] = yb;
            out[v_row + j2] = yc;
            out[v_row + j3] = yd;
        }
    }

    ssm_state[p0 + lane] = s0_a;
    ssm_state[p0 + lane + 64usize] = s1_a;
    ssm_state[p1 + lane] = s0_b;
    ssm_state[p1 + lane + 64usize] = s1_b;
    ssm_state[p2 + lane] = s0_c;
    ssm_state[p2 + lane + 64usize] = s1_c;
    ssm_state[p3 + lane] = s0_d;
    ssm_state[p3 + lane + 64usize] = s1_d;
}
/// Sub-wave8 (`8` lanes/column, `4` vec4/lane along `d_k=128`, `32` columns/WG) Gated DeltaNet recurrence.
/// Replaces full-Wave64 `plane_sum` (eliminating `ds_bpermute`) with 3-step `shuffle_sum_8` (`xor 4,2,1`)
/// and coalesced `vec4` reads/writes along contiguous 128-byte sub-wave lines.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_sub8_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta: &[f32],
    g_exp: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let tile_id = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let d_grp = tid % 8usize;

    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 32usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let col = (tile_id % n_tiles_v) * 32usize + tid / 8usize;
    let batch_u = batch as usize;

    let p_state = (vh * dv + col) * 32usize + d_grp;
    let mut s0 = ssm_state[p_state];
    let mut s1 = ssm_state[p_state + 8usize];
    let mut s2 = ssm_state[p_state + 16usize];
    let mut s3 = ssm_state[p_state + 24usize];

    for t in 0..batch_u {
        let qk_v4 = (t * nkh + kh) * 32usize + d_grp;
        let v_row = (t * nvh + vh) * dv;
        let b_val = beta[t * nvh + vh];
        let g_val = g_exp[t * nvh + vh];
        let gv = Vector::<f32, Const<4>>::new(g_val);

        let k0 = k[qk_v4];
        let k1 = k[qk_v4 + 8usize];
        let k2 = k[qk_v4 + 16usize];
        let k3 = k[qk_v4 + 24usize];

        let q0 = q[qk_v4];
        let q1 = q[qk_v4 + 8usize];
        let q2 = q[qk_v4 + 16usize];
        let q3 = q[qk_v4 + 24usize];

        s0 *= gv;
        s1 *= gv;
        s2 *= gv;
        s3 *= gv;

        let pred = shuffle_sum_8(
            dn_vec4_dot(s0, k0) + dn_vec4_dot(s1, k1) + dn_vec4_dot(s2, k2) + dn_vec4_dot(s3, k3),
        );
        let delta = b_val * (v[v_row + col] - pred);
        let dv4 = Vector::<f32, Const<4>>::new(delta);

        s0 = fma(k0, dv4, s0);
        s1 = fma(k1, dv4, s1);
        s2 = fma(k2, dv4, s2);
        s3 = fma(k3, dv4, s3);

        let y = shuffle_sum_8(
            dn_vec4_dot(s0, q0) + dn_vec4_dot(s1, q1) + dn_vec4_dot(s2, q2) + dn_vec4_dot(s3, q3),
        ) * q_scale;
        if d_grp == 0usize {
            out[v_row + col] = y;
        }
    }

    ssm_state[p_state] = s0;
    ssm_state[p_state + 8usize] = s1;
    ssm_state[p_state + 16usize] = s2;
    ssm_state[p_state + 24usize] = s3;
}
/// Fast Wave32 `vec4` Gated DeltaNet recurrence for `d_k == 128`, `d_v % 8 == 0`.
/// Each of the 32 lanes holds 1 `vec4` (`4` elements) per output column (`j0`, `j1`) with zero LDS barriers.
/// Uses `CubeDim::new_2d(32, 4)` (`8` columns per WG).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_w32_vec4_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_offset: u32,
    ba_stride: u32,
    #[comptime] fused_gates: bool,
) {
    let tile_id = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 8usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 8usize + wave * 2usize;
    let j1 = j0 + 1usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let p0 = (vh * dv + j0) * 32usize + lane;
    let p1 = (vh * dv + j1) * 32usize + lane;
    let mut s_a = ssm_state[p0];
    let mut s_b = ssm_state[p1];

    let ba_off = ba_offset as usize;
    let ba_str = ba_stride as usize;
    for t in 0..batch_u {
        let r = roff + t;
        let qk_idx = (r * nkh + kh) * 32usize + lane;
        let v_row = (r * nvh + vh) * dv;

        let b_val = if fused_gates {
            let b_raw = beta_in[r * ba_str + ba_off + vh];
            1.0f32 / (1.0f32 + f32::exp(-b_raw))
        } else {
            beta_in[r * nvh + vh]
        };
        let g_val = if fused_gates {
            let a_raw = beta_in[r * ba_str + ba_off + nvh + vh];
            let a_in = a_raw + g_or_dt[vh];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            f32::exp(sp * ssm_a[vh])
        } else {
            f32::exp(g_or_dt[r * nvh + vh])
        };
        let gv = Vector::<f32, Const<4>>::new(g_val);

        let k0 = k[qk_idx];
        let q0 = q[qk_idx];

        s_a *= gv;
        s_b *= gv;

        let pred_a = plane_sum(dn_vec4_dot(s_a, k0));
        let pred_b = plane_sum(dn_vec4_dot(s_b, k0));
        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);
        let dva = Vector::<f32, Const<4>>::new(da);
        let dvb = Vector::<f32, Const<4>>::new(db);

        s_a = fma(k0, dva, s_a);
        s_b = fma(k0, dvb, s_b);

        let y_a = plane_sum(dn_vec4_dot(s_a, q0)) * q_scale;
        let y_b = plane_sum(dn_vec4_dot(s_b, q0)) * q_scale;
        if lane == 0usize {
            out[v_row + j0] = y_a;
            out[v_row + j1] = y_b;
        }
    }

    ssm_state[p0] = s_a;
    ssm_state[p1] = s_b;
}
/// Subgroup-invariant Wave16 (`CubeDim::new_1d(64)`, 4 waves x 16 lanes) Gated DeltaNet kernel (`d_k == 128`, `d_v % 8 == 0`).
/// Uses `shuffle_sum_16` (`xor 8,4,2,1`) across 2 `Vector<f32, 4>` elements per lane (`lane` and `lane + 16`),
/// which is invariant across SIMD16, SIMD32, and SIMD64 hardware (including Intel Xe2/Xe3 variable subgroups).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_w16_vec4_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_offset: u32,
    ba_stride: u32,
    #[comptime] fused_gates: bool,
) {
    let tile_id = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let dv = d_v as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let n_tiles_v = dv / 8usize;
    let vh = tile_id / n_tiles_v;
    let kh = vh % nkh;
    let j0 = (tile_id % n_tiles_v) * 8usize + wave * 2usize;
    let j1 = j0 + 1usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let p0_lo = (vh * dv + j0) * 32usize + lane;
    let p0_hi = p0_lo + 16usize;
    let p1_lo = (vh * dv + j1) * 32usize + lane;
    let p1_hi = p1_lo + 16usize;
    let mut s_a0 = ssm_state[p0_lo];
    let mut s_a1 = ssm_state[p0_hi];
    let mut s_b0 = ssm_state[p1_lo];
    let mut s_b1 = ssm_state[p1_hi];

    let ba_off = ba_offset as usize;
    let ba_str = ba_stride as usize;
    for t in 0..batch_u {
        let r = roff + t;
        let qk_lo = (r * nkh + kh) * 32usize + lane;
        let qk_hi = qk_lo + 16usize;
        let v_row = (r * nvh + vh) * dv;

        let b_val = if fused_gates {
            let b_raw = beta_in[r * ba_str + ba_off + vh];
            1.0f32 / (1.0f32 + f32::exp(-b_raw))
        } else {
            beta_in[r * nvh + vh]
        };
        let g_val = if fused_gates {
            let a_raw = beta_in[r * ba_str + ba_off + nvh + vh];
            let a_in = a_raw + g_or_dt[vh];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            f32::exp(sp * ssm_a[vh])
        } else {
            f32::exp(g_or_dt[r * nvh + vh])
        };
        let gv = Vector::<f32, Const<4>>::new(g_val);

        let k_lo = k[qk_lo];
        let k_hi = k[qk_hi];
        let q_lo = q[qk_lo];
        let q_hi = q[qk_hi];

        s_a0 *= gv;
        s_a1 *= gv;
        s_b0 *= gv;
        s_b1 *= gv;

        let pred_a = shuffle_sum_16(dn_vec4_dot(s_a0, k_lo) + dn_vec4_dot(s_a1, k_hi));
        let pred_b = shuffle_sum_16(dn_vec4_dot(s_b0, k_lo) + dn_vec4_dot(s_b1, k_hi));
        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);
        let dva = Vector::<f32, Const<4>>::new(da);
        let dvb = Vector::<f32, Const<4>>::new(db);

        s_a0 = fma(k_lo, dva, s_a0);
        s_a1 = fma(k_hi, dva, s_a1);
        s_b0 = fma(k_lo, dvb, s_b0);
        s_b1 = fma(k_hi, dvb, s_b1);

        let y_a = shuffle_sum_16(dn_vec4_dot(s_a0, q_lo) + dn_vec4_dot(s_a1, q_hi)) * q_scale;
        let y_b = shuffle_sum_16(dn_vec4_dot(s_b0, q_lo) + dn_vec4_dot(s_b1, q_hi)) * q_scale;
        if lane == 0usize {
            out[v_row + j0] = y_a;
            out[v_row + j1] = y_b;
        }
    }

    ssm_state[p0_lo] = s_a0;
    ssm_state[p0_hi] = s_a1;
    ssm_state[p1_lo] = s_b0;
    ssm_state[p1_hi] = s_b1;
}
/// Subgroup-invariant Wave16 (`CubeDim::new_1d(128)`, 8 waves x 16 lanes) fused `B=1` Gated DeltaNet step +
/// per-head RMSNorm * sigmoid(z) + `Q8_1` quantization (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_w16_vec4_norm_q8_1_b1_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta_in: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    norm_w: &[f32],
    z: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_offset: u32,
    z_offset: u32,
    eps: f32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let vh = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let grp = tid / 16usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;

    let ba_off = ba_offset as usize;
    let b_raw = beta_in[ba_off + vh];
    let b_val = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
    let a_in = beta_in[ba_off + nvh + vh] + dt_bias[vh];
    let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
    let gv = Vector::<f32, Const<4>>::new(f32::exp(sp * ssm_a[vh]));

    let qk_lo = kh * 32usize + lane;
    let qk_hi = qk_lo + 16usize;
    let k_lo = k[qk_lo];
    let k_hi = k[qk_hi];
    let q_lo = q[qk_lo];
    let q_hi = q[qk_hi];
    let v_row = vh * dv;

    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_red = Shared::<[f32]>::new_slice(8usize);

    let cols_per_grp = dv / 8usize;
    let n_passes = cols_per_grp / 2usize;
    let w_base = grp * cols_per_grp;
    for pass in 0..n_passes {
        let j0 = w_base + pass * 2usize;
        let j1 = j0 + 1usize;
        let p0_lo = (vh * dv + j0) * 32usize + lane;
        let p0_hi = p0_lo + 16usize;
        let p1_lo = (vh * dv + j1) * 32usize + lane;
        let p1_hi = p1_lo + 16usize;
        let mut s_a0 = ssm_state[p0_lo] * gv;
        let mut s_a1 = ssm_state[p0_hi] * gv;
        let mut s_b0 = ssm_state[p1_lo] * gv;
        let mut s_b1 = ssm_state[p1_hi] * gv;

        let pred_a = shuffle_sum_16(dn_vec4_dot(s_a0, k_lo) + dn_vec4_dot(s_a1, k_hi));
        let pred_b = shuffle_sum_16(dn_vec4_dot(s_b0, k_lo) + dn_vec4_dot(s_b1, k_hi));
        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);
        let dva = Vector::<f32, Const<4>>::new(da);
        let dvb = Vector::<f32, Const<4>>::new(db);

        s_a0 = fma(k_lo, dva, s_a0);
        s_a1 = fma(k_hi, dva, s_a1);
        s_b0 = fma(k_lo, dvb, s_b0);
        s_b1 = fma(k_hi, dvb, s_b1);
        ssm_state[p0_lo] = s_a0;
        ssm_state[p0_hi] = s_a1;
        ssm_state[p1_lo] = s_b0;
        ssm_state[p1_hi] = s_b1;

        let y_a = shuffle_sum_16(dn_vec4_dot(s_a0, q_lo) + dn_vec4_dot(s_a1, q_hi)) * q_scale;
        let y_b = shuffle_sum_16(dn_vec4_dot(s_b0, q_lo) + dn_vec4_dot(s_b1, q_hi)) * q_scale;
        if lane == 0usize {
            sh_o[j0] = y_a;
            sh_o[j1] = y_b;
        }
    }
    sync_cube();

    let ve0 = if tid < dv { sh_o[tid] } else { 0.0f32 };
    let ve1 = if tid + 128usize < dv {
        sh_o[tid + 128usize]
    } else {
        0.0f32
    };
    let p_ss = shuffle_sum_16(ve0 * ve0 + ve1 * ve1);
    if lane == 0usize {
        sh_red[grp] = p_ss;
    }
    sync_cube();

    let mut total_ss = 0.0f32;
    #[unroll]
    for p in 0..8usize {
        total_ss += sh_red[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(d_v) + eps);

    let blocks_per_head = dv / 32usize;
    let active = grp < blocks_per_head;
    let c0 = grp * 32usize + lane;
    let c1 = c0 + 16usize;
    let z_off_u = z_offset as usize;
    let mut val0 = if active {
        let zv0 = z[z_off_u + v_row + c0];
        let sig_z0 = 1.0f32 / (1.0f32 + f32::exp(-zv0));
        sh_o[c0] * inv_rms * norm_w[c0] * sig_z0
    } else {
        0.0f32
    };
    let mut val1 = if active {
        let zv1 = z[z_off_u + v_row + c1];
        let sig_z1 = 1.0f32 / (1.0f32 + f32::exp(-zv1));
        sh_o[c1] * inv_rms * norm_w[c1] * sig_z1
    } else {
        0.0f32
    };
    if comptime!(apply_fwht) {
        let mut w0 = val0 + val1;
        let mut w1 = val0 - val1;
        let p1a = plane_shuffle_xor(w0, 1u32);
        w0 = select((lane & 1usize) != 0usize, p1a - w0, w0 + p1a);
        let p1b = plane_shuffle_xor(w1, 1u32);
        w1 = select((lane & 1usize) != 0usize, p1b - w1, w1 + p1b);
        let p2a = plane_shuffle_xor(w0, 2u32);
        w0 = select((lane & 2usize) != 0usize, p2a - w0, w0 + p2a);
        let p2b = plane_shuffle_xor(w1, 2u32);
        w1 = select((lane & 2usize) != 0usize, p2b - w1, w1 + p2b);
        let p4a = plane_shuffle_xor(w0, 4u32);
        w0 = select((lane & 4usize) != 0usize, p4a - w0, w0 + p4a);
        let p4b = plane_shuffle_xor(w1, 4u32);
        w1 = select((lane & 4usize) != 0usize, p4b - w1, w1 + p4b);
        let p8a = plane_shuffle_xor(w0, 8u32);
        w0 = select((lane & 8usize) != 0usize, p8a - w0, w0 + p8a);
        let p8b = plane_shuffle_xor(w1, 8u32);
        w1 = select((lane & 8usize) != 0usize, p8b - w1, w1 + p8b);
        val0 = w0 * 0.176_776_7_f32;
        val1 = w1 * 0.176_776_7_f32;
    }

    let amax = shuffle_max_16(select(
        active,
        f32::max(f32::abs(val0), f32::abs(val1)),
        0.0f32,
    ));
    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);

    let q0 = i32::cast_from(f32::clamp(f32::round(val0 * inv_d), -127.0f32, 127.0f32));
    let b0_lo = u32::reinterpret(q0) & 0xFFu32;
    let b1_lo = plane_shuffle_xor(b0_lo, 1u32);
    let pair_lo = b0_lo | (b1_lo << 8u32);
    let pair_hi_lo = plane_shuffle_xor(pair_lo, 2u32);
    let word_lo = pair_lo | (pair_hi_lo << 16u32);

    let q1 = i32::cast_from(f32::clamp(f32::round(val1 * inv_d), -127.0f32, 127.0f32));
    let b0_hi = u32::reinterpret(q1) & 0xFFu32;
    let b1_hi = plane_shuffle_xor(b0_hi, 1u32);
    let pair_hi = b0_hi | (b1_hi << 8u32);
    let pair_hi_hi = plane_shuffle_xor(pair_hi, 2u32);
    let word_hi = pair_hi | (pair_hi_hi << 16u32);

    if comptime!(write_sums) {
        let mut q_sum = select(active, q0 + q1, 0i32);
        q_sum += plane_shuffle_xor(q_sum, 8u32);
        q_sum += plane_shuffle_xor(q_sum, 4u32);
        q_sum += plane_shuffle_xor(q_sum, 2u32);
        q_sum += plane_shuffle_xor(q_sum, 1u32);
        if active && lane == 0usize {
            x_q8_sums[vh * blocks_per_head + grp] = u32::reinterpret(q_sum);
        }
    }

    if active && (lane % 4usize) == 0usize {
        let blk_idx = vh * blocks_per_head + grp;
        if lane == 0usize {
            x_q8_scales[blk_idx] = d;
        }
        x_q8_qs[blk_idx * 8usize + lane / 4usize] = word_lo;
        x_q8_qs[blk_idx * 8usize + 4usize + lane / 4usize] = word_hi;
    }
}
/// Fused Wave32 `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + `Q8_1` quantization
/// (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`). One WG per value head (`CubeDim::new_1d(256)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_rule_step_128_w32_vec4_norm_q8_1_b1_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    v: &[f32],
    beta_in: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    norm_w: &[f32],
    z: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_offset: u32,
    z_offset: u32,
    eps: f32,
    #[comptime] apply_fwht: bool,
    #[comptime] write_sums: bool,
) {
    let vh = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let wave = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;

    let ba_off = ba_offset as usize;
    let b_raw = beta_in[ba_off + vh];
    let b_val = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
    let a_in = beta_in[ba_off + nvh + vh] + dt_bias[vh];
    let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
    let gv = Vector::<f32, Const<4>>::new(f32::exp(sp * ssm_a[vh]));

    let qk_idx = kh * 32usize + lane;
    let k0 = k[qk_idx];
    let q0 = q[qk_idx];
    let v_row = vh * dv;

    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_red = Shared::<[f32]>::new_slice(8usize);

    let cols_per_wave = dv / 8usize;
    let n_passes = cols_per_wave / 2usize;
    let w_base = wave * cols_per_wave;
    for pass in 0..n_passes {
        let j0 = w_base + pass * 2usize;
        let j1 = j0 + 1usize;
        let p0 = (vh * dv + j0) * 32usize + lane;
        let p1 = (vh * dv + j1) * 32usize + lane;
        let mut s_a = ssm_state[p0] * gv;
        let mut s_b = ssm_state[p1] * gv;

        let pred_a = plane_sum(dn_vec4_dot(s_a, k0));
        let pred_b = plane_sum(dn_vec4_dot(s_b, k0));
        let da = b_val * (v[v_row + j0] - pred_a);
        let db = b_val * (v[v_row + j1] - pred_b);

        s_a = fma(k0, Vector::<f32, Const<4>>::new(da), s_a);
        s_b = fma(k0, Vector::<f32, Const<4>>::new(db), s_b);
        ssm_state[p0] = s_a;
        ssm_state[p1] = s_b;

        let y_a = plane_sum(dn_vec4_dot(s_a, q0)) * q_scale;
        let y_b = plane_sum(dn_vec4_dot(s_b, q0)) * q_scale;
        if lane == 0usize {
            sh_o[j0] = y_a;
            sh_o[j1] = y_b;
        }
    }
    sync_cube();

    let v_elem = if tid < dv { sh_o[tid] } else { 0.0f32 };
    let p_ss = plane_sum(v_elem * v_elem);
    if lane == 0usize {
        sh_red[wave] = p_ss;
    }
    sync_cube();

    let mut total_ss = 0.0f32;
    #[unroll]
    for p in 0..8usize {
        total_ss += sh_red[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_ss / f32::cast_from(d_v) + eps);

    let blocks_per_head = dv / 32usize;
    let active = wave < blocks_per_head;
    let c_off = wave * 32usize + lane;
    let mut val = if active {
        let zv = z[(z_offset as usize) + v_row + c_off];
        let sig_z = 1.0f32 / (1.0f32 + f32::exp(-zv));
        sh_o[c_off] * inv_rms * norm_w[c_off] * sig_z
    } else {
        0.0f32
    };
    if comptime!(apply_fwht) {
        let p1 = plane_shuffle_xor(val, 1u32);
        val = select((lane & 1usize) != 0usize, p1 - val, val + p1);
        let p2 = plane_shuffle_xor(val, 2u32);
        val = select((lane & 2usize) != 0usize, p2 - val, val + p2);
        let p4 = plane_shuffle_xor(val, 4u32);
        val = select((lane & 4usize) != 0usize, p4 - val, val + p4);
        let p8 = plane_shuffle_xor(val, 8u32);
        val = select((lane & 8usize) != 0usize, p8 - val, val + p8);
        let p16 = plane_shuffle_xor(val, 16u32);
        val = select((lane & 16usize) != 0usize, p16 - val, val + p16);
        val *= 0.176_776_7_f32;
    }
    crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
        val,
        active,
        lane,
        vh * blocks_per_head + wave,
        0usize,
        nvh * blocks_per_head,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        write_sums,
    );
}
