use super::*;

/// Stage 2 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// recurses chunk-by-chunk with register-resident `S`, computing `U_new = U_c - W_c @ S`,
/// inter+intra-chunk outputs `O_c`, and rank-32 state update `S = S * exp(g_end) + K_scaled^T @ U_new`.
/// Grid: `(n_v_heads, d_v / 8, 1)`, `CubeDim::new_2d(32, 4)` (4 Wave32s, 2 columns/wave).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn deltanet_wy_chunk_recurrence_kernel(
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
pub(in super::super) fn deltanet_wy_chunk_recurrence_w16_kernel(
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
