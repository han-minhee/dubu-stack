use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::backend::{GpuBuffer, UmaDevice};

const MAX_CHANNELS_PER_CUBE: usize = 128;
const MAX_CONV_HIST: usize = 16;

/// Causal dilated depthwise 1D convolution with persistent state ring + optional SiLU activation.
/// Used for Qwen 4 Gated DeltaNet (`dilation = 1, apply_silu = true`) and Qwen 4 PLE conv
/// (`dilation = ple_ngram_size, apply_silu = true`).
///
/// Layout:
/// - `x`: `[batch, channels]`
/// - `conv_state`: `[hist_len, channels]` where `hist_len = (kernel_size - 1) * dilation` (`<= 16`)
/// - `conv_weight`: `[channels, kernel_size]` (row-major: `conv_weight[c * kernel_size + k]`)
/// - `out`: `[batch, channels]`
#[cube(launch_unchecked)]
fn ssm_conv1d_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    out: &mut [f32],
    batch: u32,
    row_offset: u32,
    x_stride: u32,
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    #[comptime] apply_silu: bool,
) {
    let tid = UNIT_POS_X as usize;
    let c = (CUBE_POS_X as usize) * MAX_CHANNELS_PER_CUBE + tid;
    let xs = x_stride as usize;
    let ch = channels as usize;
    let ksize = kernel_size as usize;
    let dil = dilation as usize;
    let hist = (ksize - 1usize) * dil;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let mut sh_state = Shared::<[f32]>::new_slice(MAX_CHANNELS_PER_CUBE * MAX_CONV_HIST);
    if c < ch {
        for s in 0..hist {
            sh_state[tid * MAX_CONV_HIST + s] = conv_state[s * ch + c];
        }
    }

    if c < ch {
        for t in 0..batch_u {
            let mut acc = 0.0f32;
            for k in 0..ksize {
                let src_pos = t + hist - (ksize - 1usize - k) * dil;
                let xv = if src_pos < hist {
                    sh_state[tid * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c]
                };
                acc += xv * conv_weight[c * ksize + k];
            }
            if apply_silu {
                acc = acc / (1.0f32 + f32::exp(-acc));
            }
            out[(roff + t) * ch + c] = acc;
        }

        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_state[tid * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c]
            };
            conv_state[s * ch + c] = val;
        }
    }
}

/// Gated DeltaNet recurrence across `batch` steps on GPU:
/// Generic fallback for arbitrary `(d_k, d_v)`. Internal `ssm_state` layout is `[n_v_heads, d_v, d_k]`
/// (`state_base + j * dk + i`, contiguous along `d_k`) so Wave64 lanes access coalesced memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_kernel(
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
fn gated_delta_rule_step_128_kernel(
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
fn gated_delta_rule_step_128_4col_kernel(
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

#[cube]
fn shuffle_sum_8(val: f32) -> f32 {
    let mut x = val;
    x += plane_shuffle_xor(x, 4u32);
    x += plane_shuffle_xor(x, 2u32);
    x += plane_shuffle_xor(x, 1u32);
    x
}

#[cube]
pub(crate) fn shuffle_sum_16(val: f32) -> f32 {
    let mut x = val;
    x += plane_shuffle_xor(x, 8u32);
    x += plane_shuffle_xor(x, 4u32);
    x += plane_shuffle_xor(x, 2u32);
    x += plane_shuffle_xor(x, 1u32);
    x
}

#[cube]
fn shuffle_max_16(val: f32) -> f32 {
    let mut x = val;
    x = f32::max(x, plane_shuffle_xor(x, 8u32));
    x = f32::max(x, plane_shuffle_xor(x, 4u32));
    x = f32::max(x, plane_shuffle_xor(x, 2u32));
    x = f32::max(x, plane_shuffle_xor(x, 1u32));
    x
}

#[cube]
fn dn_vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    fma(
        a.extract(0usize),
        b.extract(0usize),
        fma(
            a.extract(1usize),
            b.extract(1usize),
            fma(
                a.extract(2usize),
                b.extract(2usize),
                a.extract(3usize) * b.extract(3usize),
            ),
        ),
    )
}

/// Sub-wave8 (`8` lanes/column, `4` vec4/lane along `d_k=128`, `32` columns/WG) Gated DeltaNet recurrence.
/// Replaces full-Wave64 `plane_sum` (eliminating `ds_bpermute`) with 3-step `shuffle_sum_8` (`xor 4,2,1`)
/// and coalesced `vec4` reads/writes along contiguous 128-byte sub-wave lines.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_128_sub8_kernel(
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
fn gated_delta_rule_step_128_w32_vec4_kernel(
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
fn gated_delta_rule_step_128_w16_vec4_kernel(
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
fn gated_delta_rule_step_128_w16_vec4_norm_q8_1_b1_kernel(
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
fn gated_delta_rule_step_128_w32_vec4_norm_q8_1_b1_kernel(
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
    crate::hyperconn::quantize_subblock32_q8_1_inner(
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

/// Fused DeltaNet Conv1D + SiLU + Q/K/V split + head L2-normalization.
/// Reads `[0..conv_ch]` from strided `qkv_gate [batch, x_stride]`, applies depthwise causal conv1d
/// (`hist = d_conv - 1`) with SiLU using and updating `conv_state [hist, conv_ch]`, then normalizes
/// each Q and K head (`x / sqrt(sum(x^2) + eps)`) in-wave before writing `q_out`, `k_out`, `v_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_conv1d_split_l2norm_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    batch: u32,
    row_offset: u32,
    x_stride: u32,
    conv_ch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    kernel_size: u32,
    eps: f32,
) {
    let h_idx = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let pdim = PLANE_DIM as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let ch = conv_ch as usize;
    let xs = x_stride as usize;
    let ksize = kernel_size as usize;
    let hist = ksize - 1usize;
    let batch_u = batch as usize;
    let roff = row_offset as usize;

    let is_q = h_idx < nkh;
    let is_k = !is_q && (h_idx < 2usize * nkh);
    let head_dim = if is_q || is_k { dk } else { dv };
    let head_local = if is_q {
        h_idx
    } else if is_k {
        h_idx - nkh
    } else {
        h_idx - 2usize * nkh
    };
    let ch_base = if is_q {
        head_local * dk
    } else if is_k {
        nkh * dk + head_local * dk
    } else {
        2usize * nkh * dk + head_local * dv
    };

    let c0_local = lane;
    let c1_local = lane + pdim;
    let c2_local = lane + 2usize * pdim;
    let c3_local = lane + 3usize * pdim;
    let c0 = ch_base + c0_local;
    let c1 = ch_base + c1_local;
    let c2 = ch_base + c2_local;
    let c3 = ch_base + c3_local;
    let act0 = c0_local < head_dim;
    let act1 = c1_local < head_dim;
    let act2 = c2_local < head_dim;
    let act3 = c3_local < head_dim;

    let mut sh_hist = Shared::<[f32]>::new_slice(MAX_CHANNELS_PER_CUBE * MAX_CONV_HIST);
    if act0 {
        for s in 0..hist {
            sh_hist[c0_local * MAX_CONV_HIST + s] = conv_state[s * ch + c0];
        }
    }
    if act1 {
        for s in 0..hist {
            sh_hist[c1_local * MAX_CONV_HIST + s] = conv_state[s * ch + c1];
        }
    }
    if act2 {
        for s in 0..hist {
            sh_hist[c2_local * MAX_CONV_HIST + s] = conv_state[s * ch + c2];
        }
    }
    if act3 {
        for s in 0..hist {
            sh_hist[c3_local * MAX_CONV_HIST + s] = conv_state[s * ch + c3];
        }
    }

    for t in 0..batch_u {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        if act0 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c0_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c0]
                };
                acc0 += xv * conv_weight[c0 * ksize + k];
            }
            acc0 = acc0 / (1.0f32 + f32::exp(-acc0));
        }
        if act1 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c1_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c1]
                };
                acc1 += xv * conv_weight[c1 * ksize + k];
            }
            acc1 = acc1 / (1.0f32 + f32::exp(-acc1));
        }
        if act2 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c2_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c2]
                };
                acc2 += xv * conv_weight[c2 * ksize + k];
            }
            acc2 = acc2 / (1.0f32 + f32::exp(-acc2));
        }
        if act3 {
            for k in 0..ksize {
                let src_pos = t + k;
                let xv = if src_pos < hist {
                    sh_hist[c3_local * MAX_CONV_HIST + src_pos]
                } else {
                    x[(roff + src_pos - hist) * xs + c3]
                };
                acc3 += xv * conv_weight[c3 * ksize + k];
            }
            acc3 = acc3 / (1.0f32 + f32::exp(-acc3));
        }

        if is_q {
            let ss = plane_sum(fma(
                acc0,
                acc0,
                fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
            ));
            let inv = 1.0f32 / f32::sqrt(ss + eps);
            let out_base = ((roff + t) * nkh + head_local) * dk;
            if act0 {
                q_out[out_base + c0_local] = acc0 * inv;
            }
            if act1 {
                q_out[out_base + c1_local] = acc1 * inv;
            }
            if act2 {
                q_out[out_base + c2_local] = acc2 * inv;
            }
            if act3 {
                q_out[out_base + c3_local] = acc3 * inv;
            }
        } else if is_k {
            let ss = plane_sum(fma(
                acc0,
                acc0,
                fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
            ));
            let inv = 1.0f32 / f32::sqrt(ss + eps);
            let out_base = ((roff + t) * nkh + head_local) * dk;
            if act0 {
                k_out[out_base + c0_local] = acc0 * inv;
            }
            if act1 {
                k_out[out_base + c1_local] = acc1 * inv;
            }
            if act2 {
                k_out[out_base + c2_local] = acc2 * inv;
            }
            if act3 {
                k_out[out_base + c3_local] = acc3 * inv;
            }
        } else {
            let out_base = ((roff + t) * nvh + head_local) * dv;
            if act0 {
                v_out[out_base + c0_local] = acc0;
            }
            if act1 {
                v_out[out_base + c1_local] = acc1;
            }
            if act2 {
                v_out[out_base + c2_local] = acc2;
            }
            if act3 {
                v_out[out_base + c3_local] = acc3;
            }
        }
    }

    if act0 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c0_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c0]
            };
            conv_state[s * ch + c0] = val;
        }
    }
    if act1 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c1_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c1]
            };
            conv_state[s * ch + c1] = val;
        }
    }
    if act2 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c2_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c2]
            };
            conv_state[s * ch + c2] = val;
        }
    }
    if act3 {
        for s in 0..hist {
            let next_pos = s + batch_u;
            let val = if next_pos < hist {
                sh_hist[c3_local * MAX_CONV_HIST + next_pos]
            } else {
                x[(roff + next_pos - hist) * xs + c3]
            };
            conv_state[s * ch + c3] = val;
        }
    }
}

/// Token-chunked parallel Conv1D + SiLU + Q/K/V split + head L2-normalization (`batch > 16`).
/// Grid: `(2 * n_k_heads + n_v_heads, batch.div_ceil(32), 1)`, reads initial `conv_state` without mutating it.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_conv1d_split_l2norm_parallel_kernel(
    x: &[f32],
    conv_state: &[f32],
    conv_weight: &[f32],
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    batch: u32,
    x_stride: u32,
    conv_ch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    kernel_size: u32,
    eps: f32,
) {
    let h_idx = CUBE_POS_X as usize;
    let t_start = (CUBE_POS_Y as usize) * 32usize;
    let t_end_raw = t_start + 32usize;
    let batch_u = batch as usize;
    let t_end = select(t_end_raw < batch_u, t_end_raw, batch_u);

    let lane = UNIT_POS_X as usize;
    let pdim = PLANE_DIM as usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let ch = conv_ch as usize;
    let xs = x_stride as usize;
    let ksize = kernel_size as usize;
    let hist = ksize - 1usize;

    let is_q = h_idx < nkh;
    let is_k = !is_q && (h_idx < 2usize * nkh);
    let head_dim = if is_q || is_k { dk } else { dv };
    let head_local = if is_q {
        h_idx
    } else if is_k {
        h_idx - nkh
    } else {
        h_idx - 2usize * nkh
    };
    let ch_base = if is_q {
        head_local * dk
    } else if is_k {
        nkh * dk + head_local * dk
    } else {
        2usize * nkh * dk + head_local * dv
    };

    let c0_local = lane;
    let c1_local = lane + pdim;
    let c2_local = lane + 2usize * pdim;
    let c3_local = lane + 3usize * pdim;
    let c0 = ch_base + c0_local;
    let c1 = ch_base + c1_local;
    let c2 = ch_base + c2_local;
    let c3 = ch_base + c3_local;
    let act0 = c0_local < head_dim;
    let act1 = c1_local < head_dim;
    let act2 = c2_local < head_dim;
    let act3 = c3_local < head_dim;

    if ksize == 4usize {
        let mut w0_0 = 0.0f32;
        let mut w0_1 = 0.0f32;
        let mut w0_2 = 0.0f32;
        let mut w0_3 = 0.0f32;
        let mut h0_0 = 0.0f32;
        let mut h0_1 = 0.0f32;
        let mut h0_2 = 0.0f32;
        if act0 {
            w0_0 = conv_weight[c0 * 4usize];
            w0_1 = conv_weight[c0 * 4usize + 1usize];
            w0_2 = conv_weight[c0 * 4usize + 2usize];
            w0_3 = conv_weight[c0 * 4usize + 3usize];
            h0_0 = if t_start < 3usize {
                conv_state[t_start * ch + c0]
            } else {
                x[(t_start - 3usize) * xs + c0]
            };
            h0_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c0]
            } else {
                x[(t_start - 2usize) * xs + c0]
            };
            h0_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c0]
            } else {
                x[(t_start - 1usize) * xs + c0]
            };
        }

        let mut w1_0 = 0.0f32;
        let mut w1_1 = 0.0f32;
        let mut w1_2 = 0.0f32;
        let mut w1_3 = 0.0f32;
        let mut h1_0 = 0.0f32;
        let mut h1_1 = 0.0f32;
        let mut h1_2 = 0.0f32;
        if act1 {
            w1_0 = conv_weight[c1 * 4usize];
            w1_1 = conv_weight[c1 * 4usize + 1usize];
            w1_2 = conv_weight[c1 * 4usize + 2usize];
            w1_3 = conv_weight[c1 * 4usize + 3usize];
            h1_0 = if t_start < 3usize {
                conv_state[t_start * ch + c1]
            } else {
                x[(t_start - 3usize) * xs + c1]
            };
            h1_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c1]
            } else {
                x[(t_start - 2usize) * xs + c1]
            };
            h1_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c1]
            } else {
                x[(t_start - 1usize) * xs + c1]
            };
        }

        let mut w2_0 = 0.0f32;
        let mut w2_1 = 0.0f32;
        let mut w2_2 = 0.0f32;
        let mut w2_3 = 0.0f32;
        let mut h2_0 = 0.0f32;
        let mut h2_1 = 0.0f32;
        let mut h2_2 = 0.0f32;
        if act2 {
            w2_0 = conv_weight[c2 * 4usize];
            w2_1 = conv_weight[c2 * 4usize + 1usize];
            w2_2 = conv_weight[c2 * 4usize + 2usize];
            w2_3 = conv_weight[c2 * 4usize + 3usize];
            h2_0 = if t_start < 3usize {
                conv_state[t_start * ch + c2]
            } else {
                x[(t_start - 3usize) * xs + c2]
            };
            h2_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c2]
            } else {
                x[(t_start - 2usize) * xs + c2]
            };
            h2_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c2]
            } else {
                x[(t_start - 1usize) * xs + c2]
            };
        }

        let mut w3_0 = 0.0f32;
        let mut w3_1 = 0.0f32;
        let mut w3_2 = 0.0f32;
        let mut w3_3 = 0.0f32;
        let mut h3_0 = 0.0f32;
        let mut h3_1 = 0.0f32;
        let mut h3_2 = 0.0f32;
        if act3 {
            w3_0 = conv_weight[c3 * 4usize];
            w3_1 = conv_weight[c3 * 4usize + 1usize];
            w3_2 = conv_weight[c3 * 4usize + 2usize];
            w3_3 = conv_weight[c3 * 4usize + 3usize];
            h3_0 = if t_start < 3usize {
                conv_state[t_start * ch + c3]
            } else {
                x[(t_start - 3usize) * xs + c3]
            };
            h3_1 = if t_start + 1usize < 3usize {
                conv_state[(t_start + 1usize) * ch + c3]
            } else {
                x[(t_start - 2usize) * xs + c3]
            };
            h3_2 = if t_start + 2usize < 3usize {
                conv_state[(t_start + 2usize) * ch + c3]
            } else {
                x[(t_start - 1usize) * xs + c3]
            };
        }

        for t in t_start..t_end {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            if act0 {
                let x0_new = x[t * xs + c0];
                let raw0 = fma(h0_0, w0_0, fma(h0_1, w0_1, fma(h0_2, w0_2, x0_new * w0_3)));
                acc0 = raw0 / (1.0f32 + f32::exp(-raw0));
                h0_0 = h0_1;
                h0_1 = h0_2;
                h0_2 = x0_new;
            }
            if act1 {
                let x1_new = x[t * xs + c1];
                let raw1 = fma(h1_0, w1_0, fma(h1_1, w1_1, fma(h1_2, w1_2, x1_new * w1_3)));
                acc1 = raw1 / (1.0f32 + f32::exp(-raw1));
                h1_0 = h1_1;
                h1_1 = h1_2;
                h1_2 = x1_new;
            }
            if act2 {
                let x2_new = x[t * xs + c2];
                let raw2 = fma(h2_0, w2_0, fma(h2_1, w2_1, fma(h2_2, w2_2, x2_new * w2_3)));
                acc2 = raw2 / (1.0f32 + f32::exp(-raw2));
                h2_0 = h2_1;
                h2_1 = h2_2;
                h2_2 = x2_new;
            }
            if act3 {
                let x3_new = x[t * xs + c3];
                let raw3 = fma(h3_0, w3_0, fma(h3_1, w3_1, fma(h3_2, w3_2, x3_new * w3_3)));
                acc3 = raw3 / (1.0f32 + f32::exp(-raw3));
                h3_0 = h3_1;
                h3_1 = h3_2;
                h3_2 = x3_new;
            }

            if is_q {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    q_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    q_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    q_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    q_out[out_base + c3_local] = acc3 * inv;
                }
            } else if is_k {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    k_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    k_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    k_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    k_out[out_base + c3_local] = acc3 * inv;
                }
            } else {
                let out_base = (t * nvh + head_local) * dv;
                if act0 {
                    v_out[out_base + c0_local] = acc0;
                }
                if act1 {
                    v_out[out_base + c1_local] = acc1;
                }
                if act2 {
                    v_out[out_base + c2_local] = acc2;
                }
                if act3 {
                    v_out[out_base + c3_local] = acc3;
                }
            }
        }
    } else {
        for t in t_start..t_end {
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            if act0 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c0]
                    } else {
                        x[(src_pos - hist) * xs + c0]
                    };
                    acc0 += xv * conv_weight[c0 * ksize + k];
                }
                acc0 = acc0 / (1.0f32 + f32::exp(-acc0));
            }
            if act1 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c1]
                    } else {
                        x[(src_pos - hist) * xs + c1]
                    };
                    acc1 += xv * conv_weight[c1 * ksize + k];
                }
                acc1 = acc1 / (1.0f32 + f32::exp(-acc1));
            }
            if act2 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c2]
                    } else {
                        x[(src_pos - hist) * xs + c2]
                    };
                    acc2 += xv * conv_weight[c2 * ksize + k];
                }
                acc2 = acc2 / (1.0f32 + f32::exp(-acc2));
            }
            if act3 {
                for k in 0..ksize {
                    let src_pos = t + k;
                    let xv = if src_pos < hist {
                        conv_state[src_pos * ch + c3]
                    } else {
                        x[(src_pos - hist) * xs + c3]
                    };
                    acc3 += xv * conv_weight[c3 * ksize + k];
                }
                acc3 = acc3 / (1.0f32 + f32::exp(-acc3));
            }

            if is_q {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    q_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    q_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    q_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    q_out[out_base + c3_local] = acc3 * inv;
                }
            } else if is_k {
                let ss = plane_sum(fma(
                    acc0,
                    acc0,
                    fma(acc1, acc1, fma(acc2, acc2, acc3 * acc3)),
                ));
                let inv = 1.0f32 / f32::sqrt(ss + eps);
                let out_base = (t * nkh + head_local) * dk;
                if act0 {
                    k_out[out_base + c0_local] = acc0 * inv;
                }
                if act1 {
                    k_out[out_base + c1_local] = acc1 * inv;
                }
                if act2 {
                    k_out[out_base + c2_local] = acc2 * inv;
                }
                if act3 {
                    k_out[out_base + c3_local] = acc3 * inv;
                }
            } else {
                let out_base = (t * nvh + head_local) * dv;
                if act0 {
                    v_out[out_base + c0_local] = acc0;
                }
                if act1 {
                    v_out[out_base + c1_local] = acc1;
                }
                if act2 {
                    v_out[out_base + c2_local] = acc2;
                }
                if act3 {
                    v_out[out_base + c3_local] = acc3;
                }
            }
        }
    }
}

/// Persist trailing `hist = kernel_size - 1` tokens into `conv_state` after parallel Conv1D (`batch > hist`).
#[cube(launch_unchecked)]
fn deltanet_conv1d_update_state_kernel(
    x: &[f32],
    conv_state: &mut [f32],
    batch: u32,
    x_stride: u32,
    conv_ch: u32,
    hist: u32,
) {
    let c = ABSOLUTE_POS as usize;
    let ch = conv_ch as usize;
    if c < ch {
        let batch_u = batch as usize;
        let xs = x_stride as usize;
        let h_u = hist as usize;
        for s in 0..h_u {
            let src_t = s + batch_u - h_u;
            conv_state[s * ch + c] = x[src_t * xs + c];
        }
    }
}

/// Softplus + negative log-decay computation for Gated DeltaNet `g` and sigmoid `beta`:
/// `beta_out[i] = sigmoid(beta_raw[i])`
/// `g_out[i] = softplus(alpha[i] + dt_bias[i % n_v_heads]) * ssm_a[i % n_v_heads]`
#[cube(launch_unchecked)]
fn deltanet_gates_kernel(
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta_out: &mut [f32],
    g_out: &mut [f32],
    total: u32,
    n_v_heads: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let b = beta_raw[idx];
        beta_out[idx] = 1.0f32 / (1.0f32 + f32::exp(-b));

        let vh = idx % (n_v_heads as usize);
        let a_in = alpha[idx] + dt_bias[vh];
        // Numerically stable softplus: max(x, 0) + ln(1 + exp(-|x|))
        let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
        g_out[idx] = sp * ssm_a[vh];
    }
}

/// Fused DeltaNet gate precompute from interleaved `[beta_raw, alpha_raw]` (`[batch, 2 * n_v_heads]`):
/// writes `beta_out = sigmoid(beta_raw)` and `g_exp_out = exp(softplus(alpha_raw + dt_bias) * ssm_a)`.
#[cube(launch_unchecked)]
fn deltanet_ba_exp_gates_kernel(
    beta_alpha: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    beta_out: &mut [f32],
    g_exp_out: &mut [f32],
    total: u32,
    n_v_heads: u32,
    ba_offset: u32,
    ba_stride: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let nvh = n_v_heads as usize;
    if idx < (total as usize) {
        let t = idx / nvh;
        let vh = idx % nvh;
        let base = t * (ba_stride as usize) + (ba_offset as usize);
        let b_raw = beta_alpha[base + vh];
        beta_out[idx] = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
        let a_in = beta_alpha[base + nvh + vh] + dt_bias[vh];
        let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
        g_exp_out[idx] = f32::exp(sp * ssm_a[vh]);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_strided(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided_row(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        batch,
        0,
        x_stride,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}

/// Update one sequence's `conv_state` for slot `slot_idx` inside a batched `x [B, x_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d_slot(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided_row(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        1,
        slot_idx,
        x_stride,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}

#[allow(clippy::too_many_arguments)]
fn ssm_conv1d_strided_row(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    row_offset: usize,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    let hist = (kernel_size - 1) * dilation;
    assert!(
        hist <= MAX_CONV_HIST,
        "conv history (kernel_size-1)*dilation={hist} exceeds MAX_CONV_HIST={MAX_CONV_HIST}"
    );
    let cubes = (channels as u32).div_ceil(MAX_CHANNELS_PER_CUBE as u32);
    unsafe {
        ssm_conv1d_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(MAX_CHANNELS_PER_CUBE as u32),
            x.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            out.as_arg(),
            batch as u32,
            row_offset as u32,
            x_stride as u32,
            channels as u32,
            kernel_size as u32,
            dilation as u32,
            apply_silu,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn ssm_conv1d(
    dev: &UmaDevice,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) {
    ssm_conv1d_strided(
        dev,
        x,
        conv_state,
        conv_weight,
        out,
        batch,
        channels,
        channels,
        kernel_size,
        dilation,
        apply_silu,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    if d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64 {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(64, 4),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    if d_k == 128
        && d_v.is_multiple_of(8)
        && dev.has_fixed_plane_dim(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
    {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_w32_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    if d_k == 128
        && d_v.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
    {
        let tiles_v = d_v / 8;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_w16_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta.as_arg(),
                g.as_arg(),
                g.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                0u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                0,
                0,
                false,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = (d_v as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        gated_delta_rule_step_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            0u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}

/// Slot-indexed [`gated_delta_rule_step`] updating one sequence's `ssm_state` for `slot_idx`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_slot(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    let cube_dim = (d_v as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        gated_delta_rule_step_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            1u32,
            slot_idx as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}

/// Fast path fusing `[beta_raw, alpha_raw]` gate calculation into `gated_delta_rule_step`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_step_fused_gates_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Fast path fusing `[beta_raw, alpha_raw]` gate calculation from a strided projection buffer.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_strided(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    gated_delta_rule_step_fused_gates_inner(
        dev, q, k, v, beta_alpha, dt_bias, ssm_a, ssm_state, out, batch, 0, n_k_heads, n_v_heads,
        d_k, d_v, q_scale, ba_offset, ba_stride,
    );
}

/// Fused Wave32 `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + `Q8_1` quantization
/// (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        false,
        None,
    );
}

/// Fused `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + block-32 FWHT + `Q8_1`
/// quantization for `U_PROG24` `ssm_out` projections (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_strided_b1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        true,
        None,
    );
}

/// Fused `B=1` Gated DeltaNet step + per-head RMSNorm * sigmoid(z) + block-32 FWHT + `Q8_1_BlockSum`
/// (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`) for all v3 `dp4a` `ssm_out` projections.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
) {
    gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        ssm_state,
        norm_w,
        z,
        x_q8_qs,
        x_q8_scales,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        ba_offset,
        z_offset,
        eps,
        true,
        Some(x_q8_sums),
    );
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_fused_gates_gated_rms_q8_1_inner(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
    apply_fwht: bool,
    x_q8_sums: Option<&GpuBuffer>,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(32)
            && d_v <= 256
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1 requires dk=128, dv%32==0, dv<=256, plane_size_min>=16, vec4 alignment"
    );
    let write_sums = x_q8_sums.is_some();
    let sums_buf = x_q8_sums.unwrap_or(x_q8_qs);
    if dev.has_fixed_plane_dim(32) {
        unsafe {
            gated_delta_rule_step_128_w32_vec4_norm_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                norm_w.as_arg(),
                z.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                sums_buf.as_arg(),
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                z_offset as u32,
                eps,
                apply_fwht,
                write_sums,
            );
        }
    } else {
        unsafe {
            gated_delta_rule_step_128_w16_vec4_norm_q8_1_b1_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, 1, 1),
                CubeDim::new_1d(128),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                norm_w.as_arg(),
                z.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                sums_buf.as_arg(),
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                z_offset as u32,
                eps,
                apply_fwht,
                write_sums,
            );
        }
    }
    dev.record_launch();
}

/// Slot-indexed [`gated_delta_rule_step_fused_gates_strided`] updating one sequence's `ssm_state`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_step_fused_gates_slot(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    slot_idx: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    gated_delta_rule_step_fused_gates_inner(
        dev, q, k, v, beta_alpha, dt_bias, ssm_a, ssm_state, out, 1, slot_idx, n_k_heads,
        n_v_heads, d_k, d_v, q_scale, ba_offset, ba_stride,
    );
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_rule_step_fused_gates_inner(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    row_offset: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    let can_w32_vec4 = d_k == 128
        && d_v.is_multiple_of(8)
        && dev.has_fixed_plane_dim(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4);
    let can_w16_vec4 = d_k == 128
        && d_v.is_multiple_of(8)
        && dev.plane_size_min >= 16
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4);
    assert!(
        (d_k == 128 && d_v.is_multiple_of(8) && dev.profile.plane_dim == 64)
            || can_w32_vec4
            || can_w16_vec4,
        "gated_delta_rule_step_fused_gates requires dk=128, dv%8==0, plane_dim=64 or plane_size_min>=16(vec4)"
    );
    let tiles_v = d_v / 8;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    if can_w32_vec4 {
        unsafe {
            gated_delta_rule_step_128_w32_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                row_offset as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if can_w16_vec4 && dev.profile.plane_dim != 64 {
        unsafe {
            gated_delta_rule_step_128_w16_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                row_offset as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        gated_delta_rule_step_128_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            row_offset as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            ba_offset as u32,
            ba_stride as u32,
            true,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm(
    dev: &UmaDevice,
    qkv_gate: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    batch: usize,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    let pdim = dev.profile.plane_dim as usize;
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    assert!(
        d_k <= 4 * pdim
            && d_v <= 4 * pdim
            && d_k <= MAX_CHANNELS_PER_CUBE
            && d_v <= MAX_CHANNELS_PER_CUBE
            && kernel_size >= 1
            && (kernel_size - 1) <= MAX_CONV_HIST,
        "deltanet_conv1d_split_l2norm shape unsupported: dk={d_k}, dv={d_v}, k={kernel_size}, plane_dim={pdim}"
    );
    let total_heads = (2 * n_k_heads + n_v_heads) as u32;
    let hist = kernel_size - 1;
    if batch > 16 && batch > hist {
        let t_chunks = batch.div_ceil(32) as u32;
        unsafe {
            deltanet_conv1d_split_l2norm_parallel_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_heads, t_chunks, 1),
                CubeDim::new_1d(pdim as u32),
                qkv_gate.as_arg(),
                conv_state.as_arg(),
                conv_weight.as_arg(),
                q_out.as_arg(),
                k_out.as_arg(),
                v_out.as_arg(),
                batch as u32,
                x_stride as u32,
                conv_ch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_k as u32,
                d_v as u32,
                kernel_size as u32,
                eps,
            );
        }
        dev.record_launch();
        if hist > 0 {
            let st_cubes = (conv_ch as u32).div_ceil(256);
            unsafe {
                deltanet_conv1d_update_state_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(st_cubes, 1, 1),
                    CubeDim::new_1d(256),
                    qkv_gate.as_arg(),
                    conv_state.as_arg(),
                    batch as u32,
                    x_stride as u32,
                    conv_ch as u32,
                    hist as u32,
                );
            }
            dev.record_launch();
        }
        return;
    }
    unsafe {
        deltanet_conv1d_split_l2norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_heads, 1, 1),
            CubeDim::new_1d(pdim as u32),
            qkv_gate.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            batch as u32,
            0u32,
            x_stride as u32,
            conv_ch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            kernel_size as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// Slot-indexed [`deltanet_conv1d_split_l2norm`] updating one sequence's `conv_state` for `slot_idx`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_conv1d_split_l2norm_slot(
    dev: &UmaDevice,
    qkv_gate: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    slot_idx: usize,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) {
    let pdim = dev.profile.plane_dim as usize;
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let total_heads = (2 * n_k_heads + n_v_heads) as u32;
    unsafe {
        deltanet_conv1d_split_l2norm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_heads, 1, 1),
            CubeDim::new_1d(pdim as u32),
            qkv_gate.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            q_out.as_arg(),
            k_out.as_arg(),
            v_out.as_arg(),
            1u32,
            slot_idx as u32,
            x_stride as u32,
            conv_ch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_k as u32,
            d_v as u32,
            kernel_size as u32,
            eps,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn deltanet_gates(
    dev: &UmaDevice,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_out: &GpuBuffer,
    g_out: &GpuBuffer,
    batch: usize,
    n_v_heads: usize,
) {
    let total = batch * n_v_heads;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        deltanet_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_out.as_arg(),
            g_out.as_arg(),
            total as u32,
            n_v_heads as u32,
        );
    }
    dev.record_launch();
}

/// Stage 1 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// computes per-chunk cumulative log-decay `g_cum`, solves `(I + A) W = beta * exp(g_cum) * K`
/// and `(I + A) U = beta * V`, and optionally precomputes causal `M_qk` via Wave32 `16x16x16` WMMA.
/// Grid: `(batch.div_ceil(32), n_v_heads, 1)`, `CubeDim: 128` (4 Wave32s).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_wy_chunk_prep_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    wy_w: &mut [f32],
    wy_u: &mut [f32],
    wy_gcum: &mut [f32],
    wy_m: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_off: u32,
    ba_str: u32,
    #[comptime] fused_gates: bool,
    #[comptime] write_m_wmma: bool,
) {
    let c = CUBE_POS_X as usize;
    let vh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let t_base = c * 32usize;
    let batch_u = batch as usize;
    let len = (batch_u - t_base).min(32usize);

    let mut sh_k = Shared::<[f32]>::new_slice(4096usize);
    let mut sh_a = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_beta = Shared::<[f32]>::new_slice(32usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    for r in 0..len {
        let kv = k[((t_base + r) * nkh + kh) * 128usize + tid];
        sh_k[r * 128usize + tid] = kv;
    }
    if tid < 32usize {
        if tid < len {
            let t = t_base + tid;
            if fused_gates {
                let row = t * (ba_str as usize) + (ba_off as usize);
                let b_raw = beta_in[row + vh];
                sh_beta[tid] = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
                let a_in = beta_in[row + nvh + vh] + g_or_dt[vh];
                let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
                sh_gcum[tid] = sp * ssm_a[vh];
            } else {
                sh_beta[tid] = beta_in[t * nvh + vh];
                sh_gcum[tid] = g_or_dt[t * nvh + vh];
            }
        } else {
            sh_beta[tid] = 0.0f32;
            sh_gcum[tid] = 0.0f32;
        }
    }
    sync_cube();

    if tid == 0usize {
        let mut acc_g = 0.0f32;
        for r in 0..len {
            acc_g += sh_gcum[r];
            sh_gcum[r] = acc_g;
            wy_gcum[(t_base + r) * nvh + vh] = acc_g;
        }
    }
    sync_cube();

    if write_m_wmma {
        let mut sh_k_f16 = Shared::<[f16]>::new_slice(4352usize);
        let mut sh_q_f16 = Shared::<[f16]>::new_slice(4352usize);
        let mut sh_tmp = Shared::<[f32]>::new_slice(1024usize);
        for r in 0..len {
            sh_k_f16[r * 136usize + tid] = f16::cast_from(sh_k[r * 128usize + tid]);
            sh_q_f16[r * 136usize + tid] =
                f16::cast_from(q[((t_base + r) * nkh + kh) * 128usize + tid]);
        }
        for r in len..32usize {
            sh_k_f16[r * 136usize + tid] = f16::new(0.0f32);
            sh_q_f16[r * 136usize + tid] = f16::new(0.0f32);
        }
        sync_cube();
        let qm = p / 2usize;
        let qn = p % 2usize;
        let mut a_mat = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut b_mat = unsafe {
            cmma::Matrix::<f16>::uninitialized(
                MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                MatrixLayout::ColMajor,
            )
        };
        let c_kk = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let c_qk = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_k_f16.slice((qm * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::load(
                &mut b_mat,
                sh_k_f16.slice((qn * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_kk, &c_kk);
            cmma::load(
                &mut a_mat,
                sh_q_f16.slice((qm * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_qk, &c_qk);
        }

        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_kk,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let r = qm * 16usize + (idx / 16usize);
            let j = qn * 16usize + (idx % 16usize);
            let dot = sh_tmp[tmp_base + idx];
            let a_val = if j < r && r < len {
                sh_beta[r] * f32::exp(sh_gcum[r] - sh_gcum[j]) * dot
            } else {
                select(r == j && r < len, 1.0f32, 0.0f32)
            };
            sh_a[r * 32usize + j] = a_val;
        }
        sync_plane();

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_qk,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let m_base = (c * nvh + vh) * 1024usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let r = qm * 16usize + (idx / 16usize);
            let j = qn * 16usize + (idx % 16usize);
            let qk = sh_tmp[tmp_base + idx];
            let m_val = if j <= r && r < len && j < len {
                qk * q_scale * f32::exp(sh_gcum[r] - sh_gcum[j])
            } else {
                0.0f32
            };
            wy_m[m_base + r * 32usize + j] = m_val;
        }
        sync_cube();
    } else {
        // Scalar f32 strictly lower-triangular A[r, j] = beta[r] * exp(g_cum[r] - g_cum[j]) * <k_r, k_j>
        let mut idx = tid;
        while idx < 1024usize {
            let r = idx / 32usize;
            let j = idx % 32usize;
            let mut val = select(r == j && r < len, 1.0f32, 0.0f32);
            if j < r && r < len {
                let mut dot = 0.0f32;
                for d in 0..128usize {
                    dot += sh_k[r * 128usize + d] * sh_k[j * 128usize + d];
                }
                val = sh_beta[r] * f32::exp(sh_gcum[r] - sh_gcum[j]) * dot;
            }
            sh_a[idx] = val;
            idx += 128usize;
        }
        sync_cube();
    }

    // Invert (I + A) in-place in `sh_a` row-by-row using threads `0..32` with uniform cube barriers.
    for r in 1..len {
        let mut sum = 0.0f32;
        if tid < r {
            sum = -sh_a[r * 32usize + tid];
            for m in (tid + 1usize)..r {
                sum -= sh_a[r * 32usize + m] * sh_a[m * 32usize + tid];
            }
        }
        sync_cube();
        if tid < r {
            sh_a[r * 32usize + tid] = sum;
        }
        sync_cube();
    }

    // Compute W = T @ (beta * exp(g_cum) * K), one thread per d_k column `tid in 0..128`.
    for r in 0..len {
        sh_k[r * 128usize + tid] = sh_k[r * 128usize + tid] * sh_beta[r] * f32::exp(sh_gcum[r]);
    }
    for r in 0..len {
        let mut acc = sh_k[r * 128usize + tid];
        for m in 0..r {
            acc += sh_a[r * 32usize + m] * sh_k[m * 128usize + tid];
        }
        wy_w[((t_base + r) * nvh + vh) * 128usize + tid] = acc;
    }

    // Compute U = T @ (beta * V), tiling d_v by 128 columns cleanly.
    let mut col_base = 0usize;
    while col_base < dv {
        let vc = col_base + tid;
        if vc < dv {
            for r in 0..len {
                sh_k[r * 128usize + tid] = sh_beta[r] * v[((t_base + r) * nvh + vh) * dv + vc];
            }
            for r in 0..len {
                let mut acc = sh_k[r * 128usize + tid];
                for m in 0..r {
                    acc += sh_a[r * 32usize + m] * sh_k[m * 128usize + tid];
                }
                wy_u[((t_base + r) * nvh + vh) * dv + vc] = acc;
            }
        }
        col_base += 128usize;
    }
}

/// Stage 2 WMMA (`16x16x16` `f16 -> f32`) of Chunked WY-Transform (`C = 32, d_k = 128, d_v % 32 == 0`).
/// Grid: `(n_v_heads, d_v / 32, 1)`, `CubeDim: 128` (4 Wave32s, `29.1 KiB` LDS -> 2 WGs/CU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_wy_chunk_recurrence_wmma_kernel(
    q: &[f32],
    k: &[f32],
    wy_w: &[f32],
    wy_u: &[f32],
    wy_gcum: &[f32],
    wy_m: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let qm = p / 2usize;
    let qn = p % 2usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);
    let v_tile_base = tv * 32usize;

    let mut sh_s = Shared::<[f32]>::new_slice(4096usize);
    let mut sh_u = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_a = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_b = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    // Load initial ssm_state [nvh, dv, 128] -> sh_s [128, 32] (transposed once on entry).
    let s_k = lane * 4usize;
    #[unroll]
    for lc_off in 0..8usize {
        let lc = p * 8usize + lc_off;
        let sb = (vh * dv + v_tile_base + lc) * 128usize + s_k;
        sh_s[s_k * 32usize + lc] = ssm_state[sb];
        sh_s[(s_k + 1usize) * 32usize + lc] = ssm_state[sb + 1usize];
        sh_s[(s_k + 2usize) * 32usize + lc] = ssm_state[sb + 2usize];
        sh_s[(s_k + 3usize) * 32usize + lc] = ssm_state[sb + 3usize];
    }
    sync_cube();

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let r4_row = tid / 32usize;
    let lk = lane;
    let lc = lane;

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < 32usize {
            sh_gcum[tid] = if tid < len {
                wy_gcum[(t_base + tid) * nvh + vh]
            } else {
                0.0f32
            };
        }
        #[unroll]
        for pass in 0..8usize {
            let r = pass * 4usize + r4_row;
            sh_u[r * 32usize + lc] = if r < len {
                wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc]
            } else {
                0.0f32
            };
        }
        sync_cube();

        // 1. U_new = U_c - W_c @ S (4 BK=32 K-slices)
        let c_ws = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let r = pass * 4usize + r4_row;
                sh_a[r * 40usize + lk] = if r < len {
                    f16::cast_from(wy_w[((t_base + r) * nvh + vh) * 128usize + k0 + lk])
                } else {
                    f16::new(0.0f32)
                };
                sh_b[lc * 40usize + r] = f16::cast_from(sh_s[(k0 + r) * 32usize + lc]);
            }
            sync_cube();
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_ws, &c_ws);
            }
            sync_cube();
        }
        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_ws,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ur = qm * 16usize + (idx / 16usize);
            let uc = qn * 16usize + (idx % 16usize);
            sh_u[ur * 32usize + uc] -= sh_tmp[tmp_base + idx];
        }
        sync_cube();

        // 2. O_c = (diag(exp(g_cum) * q_scale) * Q_c) @ S + wy_m @ U_new into single c_o accumulator
        let c_o = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let r = pass * 4usize + r4_row;
                sh_a[r * 40usize + lk] = if r < len {
                    let scale_r = f32::exp(sh_gcum[r]) * q_scale;
                    f16::cast_from(q[((t_base + r) * nkh + kh) * 128usize + k0 + lk] * scale_r)
                } else {
                    f16::new(0.0f32)
                };
                sh_b[lc * 40usize + r] = f16::cast_from(sh_s[(k0 + r) * 32usize + lc]);
            }
            sync_cube();
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
            }
            sync_cube();
        }

        // Intra-chunk M_qk @ U_new (leaves U_new^T in sh_b for step 3!)
        let m_base = (c * nvh + vh) * 1024usize;
        #[unroll]
        for pass in 0..8usize {
            let r = pass * 4usize + r4_row;
            sh_a[r * 40usize + lk] = f16::cast_from(wy_m[m_base + r * 32usize + lk]);
            sh_b[lc * 40usize + r] = if r < len {
                f16::cast_from(sh_u[r * 32usize + lc])
            } else {
                f16::new(0.0f32)
            };
        }
        sync_cube();
        #[unroll]
        for j_sub in 0..2usize {
            let j_off = j_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_a.slice((qm * 16usize) * 40usize + j_off, 1280usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_b.slice((qn * 16usize) * 40usize + j_off, 1280usize),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
        }
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_o,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let orow = qm * 16usize + (idx / 16usize);
            let ocol = qn * 16usize + (idx % 16usize);
            if orow < len {
                out[((t_base + orow) * nvh + vh) * dv + v_tile_base + ocol] =
                    sh_tmp[tmp_base + idx];
            }
        }
        sync_cube();

        // 3. S = S * exp(g_end) + K_scaled^T @ U_new (sh_b still holds U_new^T!)
        let g_end = sh_gcum[len - 1usize];
        let ge = f32::exp(g_end);
        let mut idx_s = tid;
        while idx_s < 4096usize {
            sh_s[idx_s] *= ge;
            idx_s += 128usize;
        }
        sync_cube();

        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let j = pass * 4usize + r4_row;
                sh_a[lk * 40usize + j] = if j < len {
                    let decay = f32::exp(g_end - sh_gcum[j]);
                    f16::cast_from(k[((t_base + j) * nkh + kh) * 128usize + k0 + lk] * decay)
                } else {
                    f16::new(0.0f32)
                };
            }
            sync_cube();
            let c_upd = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for j_sub in 0..2usize {
                let j_off = j_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + j_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + j_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_upd, &c_upd);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
                &c_upd,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let sk = k0 + qm * 16usize + (idx / 16usize);
                let sc = qn * 16usize + (idx % 16usize);
                sh_s[sk * 32usize + sc] += sh_tmp[tmp_base + idx];
            }
            sync_cube();
        }
    }

    // Write sh_s [128, 32] back to ssm_state [nvh, dv, 128].
    #[unroll]
    for lc_off in 0..8usize {
        let lc_w = p * 8usize + lc_off;
        let sb = (vh * dv + v_tile_base + lc_w) * 128usize + s_k;
        ssm_state[sb] = sh_s[s_k * 32usize + lc_w];
        ssm_state[sb + 1usize] = sh_s[(s_k + 1usize) * 32usize + lc_w];
        ssm_state[sb + 2usize] = sh_s[(s_k + 2usize) * 32usize + lc_w];
        ssm_state[sb + 3usize] = sh_s[(s_k + 3usize) * 32usize + lc_w];
    }
}

/// Stage 2 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// recurses chunk-by-chunk with register-resident `S`, computing `U_new = U_c - W_c @ S`,
/// inter+intra-chunk outputs `O_c`, and rank-32 state update `S = S * exp(g_end) + K_scaled^T @ U_new`.
/// Grid: `(n_v_heads, d_v / 8, 1)`, `CubeDim::new_2d(32, 4)` (4 Wave32s, 2 columns/wave).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_wy_chunk_recurrence_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    wy_w: &[Vector<f32, Const<4>>],
    wy_u: &[f32],
    wy_gcum: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let tid = wave * 32usize + lane;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);

    let v_tile_base = tv * 8usize;
    let j0 = v_tile_base + wave * 2usize;
    let j1 = j0 + 1usize;

    let p0 = (vh * dv + j0) * 32usize + lane;
    let p1 = (vh * dv + j1) * 32usize + lane;
    let mut s_a = ssm_state[p0];
    let mut s_b = ssm_state[p1];

    let mut sh_mat = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    let mut sh_m = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_u = Shared::<[f32]>::new_slice(256usize);
    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < len {
            sh_gcum[tid] = wy_gcum[(t_base + tid) * nvh + vh];
        }
        let total_u = len * 8usize;
        let mut idx = tid;
        while idx < total_u {
            let r = idx / 8usize;
            let lc = idx % 8usize;
            sh_u[idx] = wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc];
            idx += 128usize;
        }
        let mut r_base = 0usize;
        while r_base < len {
            let r = r_base + wave;
            if r < len {
                sh_mat[r * 32usize + lane] = wy_w[((t_base + r) * nvh + vh) * 32usize + lane];
            }
            r_base += 4usize;
        }
        sync_cube();

        // U_new = U_c - W_c @ S
        for r in 0..len {
            let wv = sh_mat[r * 32usize + lane];
            let d_a = plane_sum(dn_vec4_dot(wv, s_a));
            let d_b = plane_sum(dn_vec4_dot(wv, s_b));
            if lane == 0usize {
                sh_u[r * 8usize + wave * 2usize] -= d_a;
                sh_u[r * 8usize + wave * 2usize + 1usize] -= d_b;
            }
        }
        sync_cube();

        // Load Q_c into sh_mat
        let mut rq_base = 0usize;
        while rq_base < len {
            let r = rq_base + wave;
            if r < len {
                sh_mat[r * 32usize + lane] = q[((t_base + r) * nkh + kh) * 32usize + lane];
            }
            rq_base += 4usize;
        }
        sync_cube();

        // State output: (q_r * exp(g_cum[r]) * q_scale) @ S
        for r in 0..len {
            let qv = sh_mat[r * 32usize + lane];
            let coeff = f32::exp(sh_gcum[r]) * q_scale;
            let y_a = plane_sum(dn_vec4_dot(qv, s_a)) * coeff;
            let y_b = plane_sum(dn_vec4_dot(qv, s_b)) * coeff;
            if lane == 0usize {
                sh_o[r * 8usize + wave * 2usize] = y_a;
                sh_o[r * 8usize + wave * 2usize + 1usize] = y_b;
            }
        }

        // Intra-chunk strictly/lower-triangular M[r, j] = exp(g_cum[r] - g_cum[j]) * q_scale * <q_r, k_j>
        let mut j = wave;
        while j < len {
            let kv = k[((t_base + j) * nkh + kh) * 32usize + lane];
            let g_j = sh_gcum[j];
            for r in j..len {
                let qv = sh_mat[r * 32usize + lane];
                let qk = plane_sum(dn_vec4_dot(qv, kv));
                if lane == 0usize {
                    sh_m[r * 32usize + j] = qk * q_scale * f32::exp(sh_gcum[r] - g_j);
                }
            }
            j += 4usize;
        }
        sync_cube();

        // Combine state + intra-chunk outputs into `out` and load K_scaled into `sh_mat`.
        let mut o_idx = tid;
        while o_idx < total_u {
            let r = o_idx / 8usize;
            let lc = o_idx % 8usize;
            let mut acc = sh_o[o_idx];
            for jj in 0..(r + 1usize) {
                acc += sh_m[r * 32usize + jj] * sh_u[jj * 8usize + lc];
            }
            out[((t_base + r) * nvh + vh) * dv + v_tile_base + lc] = acc;
            o_idx += 128usize;
        }

        let g_end = sh_gcum[len - 1usize];
        let mut rk_base = 0usize;
        while rk_base < len {
            let r = rk_base + wave;
            if r < len {
                let decay_v = Vector::<f32, Const<4>>::new(f32::exp(g_end - sh_gcum[r]));
                sh_mat[r * 32usize + lane] =
                    k[((t_base + r) * nkh + kh) * 32usize + lane] * decay_v;
            }
            rk_base += 4usize;
        }
        sync_cube();

        let ge_v = Vector::<f32, Const<4>>::new(f32::exp(g_end));
        s_a *= ge_v;
        s_b *= ge_v;
        for jj in 0..len {
            let kv = sh_mat[jj * 32usize + lane];
            let u_a = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize]);
            let u_b = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize + 1usize]);
            s_a = fma(kv, u_a, s_a);
            s_b = fma(kv, u_b, s_b);
        }
        sync_cube();
    }

    ssm_state[p0] = s_a;
    ssm_state[p1] = s_b;
}

/// Subgroup-invariant Wave16 Stage 2 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill.
/// Grid: `(n_v_heads, d_v / 8, 1)`, `CubeDim::new_1d(64)` (4 Wave16 waves, 2 columns/wave, 2 vec4/lane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn deltanet_wy_chunk_recurrence_w16_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    wy_w: &[Vector<f32, Const<4>>],
    wy_u: &[f32],
    wy_gcum: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);

    let v_tile_base = tv * 8usize;
    let j0 = v_tile_base + wave * 2usize;
    let j1 = j0 + 1usize;

    let p0_lo = (vh * dv + j0) * 32usize + lane;
    let p0_hi = p0_lo + 16usize;
    let p1_lo = (vh * dv + j1) * 32usize + lane;
    let p1_hi = p1_lo + 16usize;
    let mut s_a0 = ssm_state[p0_lo];
    let mut s_a1 = ssm_state[p0_hi];
    let mut s_b0 = ssm_state[p1_lo];
    let mut s_b1 = ssm_state[p1_hi];

    let mut sh_mat = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    let mut sh_m = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_u = Shared::<[f32]>::new_slice(256usize);
    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < len {
            sh_gcum[tid] = wy_gcum[(t_base + tid) * nvh + vh];
        }
        let total_u = len * 8usize;
        let mut idx = tid;
        while idx < total_u {
            let r = idx / 8usize;
            let lc = idx % 8usize;
            sh_u[idx] = wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc];
            idx += 64usize;
        }
        let mut r_base = 0usize;
        while r_base < len {
            let r = r_base + wave;
            if r < len {
                let g_base = ((t_base + r) * nvh + vh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = wy_w[g_base];
                sh_mat[r * 32usize + lane + 16usize] = wy_w[g_base + 16usize];
            }
            r_base += 4usize;
        }
        sync_cube();

        // U_new = U_c - W_c @ S
        for r in 0..len {
            let wv0 = sh_mat[r * 32usize + lane];
            let wv1 = sh_mat[r * 32usize + lane + 16usize];
            let d_a = shuffle_sum_16(dn_vec4_dot(wv0, s_a0) + dn_vec4_dot(wv1, s_a1));
            let d_b = shuffle_sum_16(dn_vec4_dot(wv0, s_b0) + dn_vec4_dot(wv1, s_b1));
            if lane == 0usize {
                sh_u[r * 8usize + wave * 2usize] -= d_a;
                sh_u[r * 8usize + wave * 2usize + 1usize] -= d_b;
            }
        }
        sync_cube();

        // Load Q_c into sh_mat
        let mut rq_base = 0usize;
        while rq_base < len {
            let r = rq_base + wave;
            if r < len {
                let q_base = ((t_base + r) * nkh + kh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = q[q_base];
                sh_mat[r * 32usize + lane + 16usize] = q[q_base + 16usize];
            }
            rq_base += 4usize;
        }
        sync_cube();

        // State output: (q_r * exp(g_cum[r]) * q_scale) @ S
        for r in 0..len {
            let qv0 = sh_mat[r * 32usize + lane];
            let qv1 = sh_mat[r * 32usize + lane + 16usize];
            let coeff = f32::exp(sh_gcum[r]) * q_scale;
            let y_a = shuffle_sum_16(dn_vec4_dot(qv0, s_a0) + dn_vec4_dot(qv1, s_a1)) * coeff;
            let y_b = shuffle_sum_16(dn_vec4_dot(qv0, s_b0) + dn_vec4_dot(qv1, s_b1)) * coeff;
            if lane == 0usize {
                sh_o[r * 8usize + wave * 2usize] = y_a;
                sh_o[r * 8usize + wave * 2usize + 1usize] = y_b;
            }
        }

        // Intra-chunk strictly/lower-triangular M[r, j] = exp(g_cum[r] - g_cum[j]) * q_scale * <q_r, k_j>
        let mut j = wave;
        while j < len {
            let k_base = ((t_base + j) * nkh + kh) * 32usize + lane;
            let kv0 = k[k_base];
            let kv1 = k[k_base + 16usize];
            let g_j = sh_gcum[j];
            for r in j..len {
                let qv0 = sh_mat[r * 32usize + lane];
                let qv1 = sh_mat[r * 32usize + lane + 16usize];
                let qk = shuffle_sum_16(dn_vec4_dot(qv0, kv0) + dn_vec4_dot(qv1, kv1));
                if lane == 0usize {
                    sh_m[r * 32usize + j] = qk * q_scale * f32::exp(sh_gcum[r] - g_j);
                }
            }
            j += 4usize;
        }
        sync_cube();

        // Combine state + intra-chunk outputs into `out` and load K_scaled into `sh_mat`.
        let mut o_idx = tid;
        while o_idx < total_u {
            let r = o_idx / 8usize;
            let lc = o_idx % 8usize;
            let mut acc = sh_o[o_idx];
            for jj in 0..(r + 1usize) {
                acc += sh_m[r * 32usize + jj] * sh_u[jj * 8usize + lc];
            }
            out[((t_base + r) * nvh + vh) * dv + v_tile_base + lc] = acc;
            o_idx += 64usize;
        }

        let g_end = sh_gcum[len - 1usize];
        let mut rk_base = 0usize;
        while rk_base < len {
            let r = rk_base + wave;
            if r < len {
                let decay_v = Vector::<f32, Const<4>>::new(f32::exp(g_end - sh_gcum[r]));
                let k_base = ((t_base + r) * nkh + kh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = k[k_base] * decay_v;
                sh_mat[r * 32usize + lane + 16usize] = k[k_base + 16usize] * decay_v;
            }
            rk_base += 4usize;
        }
        sync_cube();

        let ge_v = Vector::<f32, Const<4>>::new(f32::exp(g_end));
        s_a0 *= ge_v;
        s_a1 *= ge_v;
        s_b0 *= ge_v;
        s_b1 *= ge_v;
        for jj in 0..len {
            let kv0 = sh_mat[jj * 32usize + lane];
            let kv1 = sh_mat[jj * 32usize + lane + 16usize];
            let u_a = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize]);
            let u_b = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize + 1usize]);
            s_a0 = fma(kv0, u_a, s_a0);
            s_a1 = fma(kv1, u_a, s_a1);
            s_b0 = fma(kv0, u_b, s_b0);
            s_b1 = fma(kv1, u_b, s_b1);
        }
        sync_cube();
    }

    ssm_state[p0_lo] = s_a0;
    ssm_state[p0_hi] = s_a1;
    ssm_state[p1_lo] = s_b0;
    ssm_state[p1_hi] = s_b1;
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill for `d_k == 128, d_v % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let n_chunks = batch.div_ceil(32) as u32;
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            g.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_u.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            0u32,
            (2 * n_v_heads) as u32,
            false,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill directly from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        wy_w,
        wy_u,
        wy_gcum,
        wy_m,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Strided Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy_fused_gates requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let n_chunks = batch.div_ceil(32) as u32;
    if dev.has_fixed_plane_dim(32) && dev.supports_cmma_f16_f32 && d_v.is_multiple_of(32) {
        let tiles_v = (d_v / 32) as u32;
        unsafe {
            deltanet_wy_chunk_prep_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_chunks, n_v_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
                true,
            );
            deltanet_wy_chunk_recurrence_wmma_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_m.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            ba_offset as u32,
            ba_stride as u32,
            true,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from interleaved `beta_alpha` (`batch > 1`, `d_k == 128`, `d_v % 16 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_4col_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        beta_tmp,
        g_exp_tmp,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from a strided projection buffer.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col_strided(
    dev: &UmaDevice,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    let can_sub8 = d_v.is_multiple_of(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
        && dev.profile.plane_dim >= 8;
    assert!(
        d_k == 128 && (can_sub8 || (d_v.is_multiple_of(16) && dev.profile.plane_dim == 64)),
        "gated_delta_rule_prefill_4col requires dk=128 and sub8 or plane_dim=64"
    );
    let total_gates = batch * n_v_heads;
    let gate_cubes = (total_gates as u32).div_ceil(256);
    unsafe {
        deltanet_ba_exp_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gate_cubes, 1, 1),
            CubeDim::new_1d(256),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            total_gates as u32,
            n_v_heads as u32,
            ba_offset as u32,
            ba_stride as u32,
        );
    }
    dev.record_launch();

    if can_sub8 {
        let tiles_v = d_v / 32;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_sub8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_tmp.as_arg(),
                g_exp_tmp.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        return;
    }

    let tiles_v = d_v / 16;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    unsafe {
        gated_delta_rule_step_128_4col_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gdp_split_l2norm_expand_kernel(
    mixed: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    v_exp: &mut [f32],
    g_exp: &mut [f32],
    beta_exp: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
    decay_min: f32,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if t >= (batch as usize) || h >= nh {
        terminate!();
    }

    let channels = nh * (dk + r_u * (dk + dv));
    let m_base = t * channels;
    let q_off = m_base + h * dk;
    let k_base = m_base + nh * dk;
    let v_base = m_base + nh * dk * (1usize + r_u);

    // L2-normalize q[t, h, :] and write into u == r_u - 1 (zeros elsewhere).
    let mut q_sq = 0.0f32;
    let mut iq = lane;
    while iq < dk {
        let qv = mixed[q_off + iq];
        q_sq += qv * qv;
        iq += stride;
    }
    let q_inv = 1.0f32 / f32::sqrt(plane_sum(q_sq) + eps);
    let mut iq2 = lane;
    while iq2 < dk {
        let qn = mixed[q_off + iq2] * q_inv;
        for u in 0..r_u {
            let dst = ((t * r_u + u) * nh + h) * dk + iq2;
            q_exp[dst] = if u == r_u - 1usize { qn } else { 0.0f32 };
        }
        iq2 += stride;
    }

    // L2-normalize k[t, u, h, :] and copy v[t, u, h, :] for u in 0..r_u.
    for u in 0..r_u {
        let exp_step = t * r_u + u;
        let k_src = k_base + (u * nh + h) * dk;
        let mut k_sq = 0.0f32;
        let mut ik = lane;
        while ik < dk {
            let kv = mixed[k_src + ik];
            k_sq += kv * kv;
            ik += stride;
        }
        let k_inv = 1.0f32 / f32::sqrt(plane_sum(k_sq) + eps);
        let mut ik2 = lane;
        while ik2 < dk {
            k_exp[(exp_step * nh + h) * dk + ik2] = mixed[k_src + ik2] * k_inv;
            ik2 += stride;
        }

        let v_src = v_base + (u * nh + h) * dv;
        let mut iv = lane;
        while iv < dv {
            v_exp[(exp_step * nh + h) * dv + iv] = mixed[v_src + iv];
            iv += stride;
        }
    }

    // Expand g (decay on u == 0, 0.0 on u > 0) and beta = sigmoid(beta_raw).
    let mut iu = lane;
    while iu < r_u {
        let exp_idx = (t * r_u + iu) * nh + h;
        let braw = beta_raw[(t * r_u + iu) * nh + h];
        beta_exp[exp_idx] = 1.0f32 / (1.0f32 + f32::exp(-braw));
        if iu == 0usize {
            let a_in = alpha[t * nh + h] + dt_bias[h];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            let mut g_val = sp * ssm_a[h];
            if decay_min < 0.0f32 {
                g_val = f32::clamp(g_val, decay_min, 0.0f32);
            }
            g_exp[exp_idx] = g_val;
        } else {
            g_exp[exp_idx] = 0.0f32;
        }
        iu += stride;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gdp_extract_gate_rmsnorm_kernel(
    dn_out_exp: &[f32],
    gate_proj: &[f32],
    ssm_norm: &[f32],
    out: &mut [f32],
    batch: u32,
    n_heads: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let nh = n_heads as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if t >= (batch as usize) || h >= nh {
        terminate!();
    }

    let src_base = ((t * r_u + (r_u - 1usize)) * nh + h) * dv;
    let dst_off = h * dv;
    let dst_base = t * nh * dv + dst_off;

    let mut sum_sq = 0.0f32;
    let mut iv = lane;
    while iv < dv {
        let g = gate_proj[dst_base + iv];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv] * silu_g;
        sum_sq += y * y;
        iv += stride;
    }
    let inv_rms = 1.0f32 / f32::sqrt(plane_sum(sum_sq) / f32::cast_from(dv) + eps);
    let mut iv2 = lane;
    while iv2 < dv {
        let g = gate_proj[dst_base + iv2];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv2] * silu_g;
        out[dst_base + iv2] = y * inv_rms * ssm_norm[dst_off + iv2];
        iv2 += stride;
    }
}

/// Split post-conv1d+SiLU GDP buffer (`[batch, n_heads * (d_k + r*(d_k+d_v))]`) into
/// expanded `[batch * r, n_heads, ...]` tensors for Householder-`r` Gated DeltaProduct.
#[allow(clippy::too_many_arguments)]
pub fn gdp_split_l2norm_expand(
    dev: &UmaDevice,
    mixed: &GpuBuffer,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    q_exp: &GpuBuffer,
    k_exp: &GpuBuffer,
    v_exp: &GpuBuffer,
    g_exp: &GpuBuffer,
    beta_exp: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
    decay_min: f32,
) {
    if batch == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim;
    unsafe {
        gdp_split_l2norm_expand_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(pdim),
            mixed.as_arg(),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            q_exp.as_arg(),
            k_exp.as_arg(),
            v_exp.as_arg(),
            g_exp.as_arg(),
            beta_exp.as_arg(),
            batch as u32,
            n_heads as u32,
            d_k as u32,
            d_v as u32,
            r_steps as u32,
            eps,
            decay_min,
        );
    }
    dev.record_launch();
}

/// Extract the final Householder step (`u = r - 1`) from `dn_out_exp`, multiply by `silu(gate_proj)`,
/// apply per-head RMSNorm across `d_v`, and scale by full `[n_heads * d_v]` `ssm_norm`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_extract_gate_rmsnorm(
    dev: &UmaDevice,
    dn_out_exp: &GpuBuffer,
    gate_proj: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
) {
    if batch == 0 {
        return;
    }
    let pdim = dev.profile.plane_dim;
    unsafe {
        gdp_extract_gate_rmsnorm_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(pdim),
            dn_out_exp.as_arg(),
            gate_proj.as_arg(),
            ssm_norm.as_arg(),
            out.as_arg(),
            batch as u32,
            n_heads as u32,
            d_v as u32,
            r_steps as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// Fused `batch == 1` Wave32 GDP Conv1d + SiLU + state update + split + L2-norm + Householder-`r` expand.
/// Reads `q_proj`, `k_proj`, `v_proj` directly, eliminating all 3 `scatter_strided_cols` + `ssm_conv1d`
/// + `gdp_split_l2norm_expand` launches.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gdp_conv1d_split_l2norm_expand_b1_kernel(
    q_proj: &[f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_state: &mut [f32],
    conv_weight: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    q_exp: &mut [f32],
    k_exp: &mut [f32],
    v_exp: &mut [f32],
    g_exp: &mut [f32],
    beta_exp: &mut [f32],
    n_heads: u32,
    d_k: u32,
    d_v: u32,
    r_steps: u32,
    conv_k: u32,
    eps: f32,
    decay_min: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let dk = d_k as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    let ksize = conv_k as usize;
    let hist = ksize - 1usize;
    if h >= nh {
        terminate!();
    }

    let ch = nh * (dk + r_u * (dk + dv));
    let mut sh_buf = Shared::<[f32]>::new_slice(512usize);

    // 1. Q conv1d + SiLU + state shift + L2-norm -> q_exp[r_u - 1, h, :] (zeros elsewhere)
    let mut q_sq = 0.0f32;
    let mut iq = lane;
    while iq < dk {
        let p_idx = h * dk + iq;
        let x_new = q_proj[p_idx];
        let c = p_idx;
        let w_base = c * ksize;
        let mut acc = 0.0f32;
        for k in 0..hist {
            acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
        }
        acc = fma(x_new, conv_weight[w_base + hist], acc);
        let qv = acc / (1.0f32 + f32::exp(-acc));
        for s in 0..hist {
            let nxt = if s + 1usize < hist {
                conv_state[(s + 1usize) * ch + c]
            } else {
                x_new
            };
            conv_state[s * ch + c] = nxt;
        }
        sh_buf[iq] = qv;
        q_sq = fma(qv, qv, q_sq);
        iq += 32usize;
    }
    let q_inv = 1.0f32 / f32::sqrt(plane_sum(q_sq) + eps);
    let mut iq2 = lane;
    while iq2 < dk {
        let qn = sh_buf[iq2] * q_inv;
        for u in 0..r_u {
            q_exp[(u * nh + h) * dk + iq2] = if u == r_u - 1usize { qn } else { 0.0f32 };
        }
        iq2 += 32usize;
    }

    // 2. K and V conv1d + SiLU + state shift (+ K L2-norm) for u in 0..r_u
    let k_ch_base = nh * dk;
    let v_ch_base = nh * dk * (1usize + r_u);
    for u in 0..r_u {
        let mut k_sq = 0.0f32;
        let mut ik = lane;
        while ik < dk {
            let p_idx = (u * nh + h) * dk + ik;
            let x_new = k_proj[p_idx];
            let c = k_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
            }
            acc = fma(x_new, conv_weight[w_base + hist], acc);
            let kv = acc / (1.0f32 + f32::exp(-acc));
            for s in 0..hist {
                let nxt = if s + 1usize < hist {
                    conv_state[(s + 1usize) * ch + c]
                } else {
                    x_new
                };
                conv_state[s * ch + c] = nxt;
            }
            sh_buf[ik] = kv;
            k_sq = fma(kv, kv, k_sq);
            ik += 32usize;
        }
        let k_inv = 1.0f32 / f32::sqrt(plane_sum(k_sq) + eps);
        let mut ik2 = lane;
        while ik2 < dk {
            k_exp[(u * nh + h) * dk + ik2] = sh_buf[ik2] * k_inv;
            ik2 += 32usize;
        }

        let mut iv = lane;
        while iv < dv {
            let p_idx = (u * nh + h) * dv + iv;
            let x_new = v_proj[p_idx];
            let c = v_ch_base + p_idx;
            let w_base = c * ksize;
            let mut acc = 0.0f32;
            for k in 0..hist {
                acc = fma(conv_state[k * ch + c], conv_weight[w_base + k], acc);
            }
            acc = fma(x_new, conv_weight[w_base + hist], acc);
            let vv = acc / (1.0f32 + f32::exp(-acc));
            for s in 0..hist {
                let nxt = if s + 1usize < hist {
                    conv_state[(s + 1usize) * ch + c]
                } else {
                    x_new
                };
                conv_state[s * ch + c] = nxt;
            }
            v_exp[p_idx] = vv;
            iv += 32usize;
        }
    }

    // 3. Expand g and beta = sigmoid(beta_raw)
    let mut iu = lane;
    while iu < r_u {
        let exp_idx = iu * nh + h;
        let braw = beta_raw[exp_idx];
        beta_exp[exp_idx] = 1.0f32 / (1.0f32 + f32::exp(-braw));
        if iu == 0usize {
            let a_in = alpha[h] + dt_bias[h];
            let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
            let mut g_val = sp * ssm_a[h];
            if decay_min < 0.0f32 {
                g_val = f32::clamp(g_val, decay_min, 0.0f32);
            }
            g_exp[exp_idx] = g_val;
        } else {
            g_exp[exp_idx] = 0.0f32;
        }
        iu += 32usize;
    }
}

/// Fused `batch == 1` Wave32 GDP Conv1d + SiLU + split + L2-norm + expand.
#[allow(clippy::too_many_arguments)]
pub fn gdp_conv1d_split_l2norm_expand_b1(
    dev: &UmaDevice,
    q_proj: &GpuBuffer,
    k_proj: &GpuBuffer,
    v_proj: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    alpha: &GpuBuffer,
    beta_raw: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    q_exp: &GpuBuffer,
    k_exp: &GpuBuffer,
    v_exp: &GpuBuffer,
    g_exp: &GpuBuffer,
    beta_exp: &GpuBuffer,
    n_heads: usize,
    d_k: usize,
    d_v: usize,
    r_steps: usize,
    conv_k: usize,
    eps: f32,
    decay_min: f32,
) {
    assert!(
        dev.has_fixed_plane_dim(32) && d_k <= 512 && conv_k >= 2,
        "gdp_conv1d_split_l2norm_expand_b1 requires Wave32, d_k<=512, conv_k>=2"
    );
    unsafe {
        gdp_conv1d_split_l2norm_expand_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(32),
            q_proj.as_arg(),
            k_proj.as_arg(),
            v_proj.as_arg(),
            conv_state.as_arg(),
            conv_weight.as_arg(),
            alpha.as_arg(),
            beta_raw.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            q_exp.as_arg(),
            k_exp.as_arg(),
            v_exp.as_arg(),
            g_exp.as_arg(),
            beta_exp.as_arg(),
            n_heads as u32,
            d_k as u32,
            d_v as u32,
            r_steps as u32,
            conv_k as u32,
            eps,
            decay_min,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1_kernel(
    dn_out_exp: &[f32],
    gate_proj: &[f32],
    ssm_norm: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    n_heads: u32,
    d_v: u32,
    r_steps: u32,
    eps: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let dv = d_v as usize;
    let r_u = r_steps as usize;
    if h >= nh {
        terminate!();
    }

    let src_base = ((r_u - 1usize) * nh + h) * dv;
    let dst_off = h * dv;
    let mut sh_y = Shared::<[f32]>::new_slice(512usize);

    let mut sum_sq = 0.0f32;
    let mut iv = lane;
    while iv < dv {
        let g = gate_proj[dst_off + iv];
        let silu_g = g / (1.0f32 + f32::exp(-g));
        let y = dn_out_exp[src_base + iv] * silu_g;
        sh_y[iv] = y;
        sum_sq = fma(y, y, sum_sq);
        iv += 32usize;
    }
    let inv_rms = 1.0f32 / f32::sqrt(plane_sum(sum_sq) / f32::cast_from(dv) + eps);

    let blks_per_h = dv / 32usize;
    let h_blk_base = h * blks_per_h;
    for b in 0..blks_per_h {
        let i = b * 32usize + lane;
        let val = sh_y[i] * inv_rms * ssm_norm[dst_off + i];
        let rot = crate::norm::shuffle_fwht32_lane(val, lane as u32);
        crate::hyperconn::quantize_subblock32_q8_1_inner(
            rot,
            true,
            lane,
            h_blk_base + b,
            0usize,
            1usize,
            q8_qs,
            q8_scales,
            q8_sums,
            true,
        );
    }
}

/// Fused `batch == 1` Wave32 GDP final-step extract + `silu(gate)` + per-head RMSNorm +
/// block-32 FWHT + `Q8_1_BlockSum` quantization.
#[allow(clippy::too_many_arguments)]
pub fn gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
    dev: &UmaDevice,
    dn_out_exp: &GpuBuffer,
    gate_proj: &GpuBuffer,
    ssm_norm: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_heads: usize,
    d_v: usize,
    r_steps: usize,
    eps: f32,
) {
    assert!(
        dev.has_fixed_plane_dim(32) && d_v.is_multiple_of(32) && d_v <= 512,
        "gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1 requires Wave32, d_v%32==0, d_v<=512"
    );
    unsafe {
        gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(32),
            dn_out_exp.as_arg(),
            gate_proj.as_arg(),
            ssm_norm.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            n_heads as u32,
            d_v as u32,
            r_steps as u32,
            eps,
        );
    }
    dev.record_launch();
}
