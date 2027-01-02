//! Single-pass CPU reference for Sol-Attn2 (`arXiv:2612.45446v1`), FWHT outlier rotation,
//! and balanced `4x4x4` spatiotemporal cube nearest-centroid token reordering.

use anyhow::{Result, ensure};

use super::sol_exp::{
    SOL_EXP_ALPHA, SOL_EXP_GROUP_SIZE, SOL_EXP_LOG2_E, pack_sol_exp_e4m3_subnormal,
    sol_exp_decode_prob_e2m1, sol_exp_folded_intercept, ue4m3_decode_scale,
    ue4m3_encode_group_scale,
};
use super::{SolAttn2Config, SolAttn2QuantMode, SolAttn2Stats};

/// Normalized Fast Walsh-Hadamard Transform (`H * x`, orthogonal `H^T = H`, `H^2 = I`).
///
/// Requires `x.len()` to be a positive power of two.
pub fn fwht_inplace(x: &mut [f32]) -> Result<()> {
    let n = x.len();
    ensure!(
        n > 0 && n.is_power_of_two(),
        "FWHT length ({n}) must be a positive power of two"
    );
    let mut h = 1usize;
    while h < n {
        for base in (0..n).step_by(h * 2) {
            for j in base..base + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let inv_sqrt = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
    Ok(())
}

/// Balanced `4x4x4` spatiotemporal cube nearest-centroid token reordering.
///
/// Partitions `(t, h, w)` into `4x4x4` cubes and orders tokens within each cube by cosine/L2
/// proximity to the cube centroid (balancing cube boundaries so tile occupancy stays uniform).
/// Returns a bijective permutation `perm` of length `t * h * w`.
pub fn reorder_spatiotemporal_cubes_4x4x4(
    t: usize,
    h: usize,
    w: usize,
    features: &[f32],
    dim: usize,
) -> Result<Vec<usize>> {
    let total = t
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| anyhow::anyhow!("spatiotemporal token count overflow"))?;
    ensure!(total > 0 && dim > 0, "t, h, w, dim must be > 0");
    ensure!(
        features.len() == total * dim,
        "features len ({}) != {} * {dim}",
        features.len(),
        total
    );

    let ct = t.div_ceil(4);
    let ch = h.div_ceil(4);
    let cw = w.div_ceil(4);
    let num_cubes = ct * ch * cw;
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_cubes];

    for ti in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let tok = (ti * h + hi) * w + wi;
                let cube_id = ((ti / 4) * ch + (hi / 4)) * cw + (wi / 4);
                buckets[cube_id].push(tok);
            }
        }
    }

    let mut perm = Vec::with_capacity(total);
    let mut centroid = vec![0.0f32; dim];
    for bucket in buckets {
        if bucket.is_empty() {
            continue;
        }
        centroid.fill(0.0);
        for &tok in &bucket {
            let row = &features[tok * dim..(tok + 1) * dim];
            for (c, &v) in centroid.iter_mut().zip(row.iter()) {
                *c += v;
            }
        }
        let inv = (bucket.len() as f32).recip();
        for c in &mut centroid {
            *c *= inv;
        }
        let mut scored: Vec<(f32, usize)> = bucket
            .into_iter()
            .map(|tok| {
                let row = &features[tok * dim..(tok + 1) * dim];
                let dist_sq: f32 = row
                    .iter()
                    .zip(centroid.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                (dist_sq, tok)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        perm.extend(scored.into_iter().map(|(_, tok)| tok));
    }
    debug_assert_eq!(perm.len(), total);
    Ok(perm)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Online softmax update for one scalar `(logit, value_slice)`.
#[inline]
fn online_update(m_run: &mut f32, l_run: &mut f32, acc: &mut [f32], logit: f32, v_row: &[f32]) {
    let m_new = m_run.max(logit);
    let alpha = (*m_run - m_new).exp();
    let p = (logit - m_new).exp();
    for (a, &vv) in acc.iter_mut().zip(v_row.iter()) {
        *a = *a * alpha + p * vv;
    }
    *l_run = *l_run * alpha + p;
    *m_run = m_new;
}

/// Symmetric 8-bit uniform quantization roundtrip of a residual slice (`[-max, +max]`).
#[inline]
fn quant_dequant_int8_slice(vals: &mut [f32]) {
    let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if max_res_is_zero(max_abs) {
        return;
    }
    let scale = max_abs / 127.0;
    let inv = scale.recip();
    for v in vals.iter_mut() {
        *v = (*v * inv).round().clamp(-127.0, 127.0) * scale;
    }
}

#[inline]
fn max_res_is_zero(m: f32) -> bool {
    m <= 1e-12
}

/// Single-pass Sol-Attn2 CPU reference supporting `Fp16Exact`, `Int8Residual`
/// (approximation-as-smoothing), and `Nvfp4SolExp` (Eqs. 7–11).
#[allow(clippy::too_many_arguments)]
pub fn sol_attn2_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    cfg: &SolAttn2Config,
) -> Result<(Vec<f32>, SolAttn2Stats)> {
    ensure!(
        n_heads > 0 && n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads),
        "n_heads ({n_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
    );
    ensure!(
        q.len() == seq_len * n_heads * head_dim
            && k.len() == seq_len * n_kv_heads * head_dim
            && v.len() == k.len(),
        "q/k/v tensor length mismatch"
    );
    if seq_len == 0 || head_dim == 0 {
        return Ok((Vec::new(), SolAttn2Stats::default()));
    }

    let gqa = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut out = vec![0.0f32; q.len()];

    // Guard short sequences: bypass directly to exact dense attention.
    if !cfg.should_activate(seq_len) {
        for qi in 0..seq_len {
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_row = &q[qi * q_stride + h * head_dim..][..head_dim];
                let mut m_run = f32::NEG_INFINITY;
                let mut l_run = 0.0f32;
                let acc = &mut out[qi * q_stride + h * head_dim..][..head_dim];
                for ki in 0..seq_len {
                    let k_row = &k[ki * kv_stride + kvh * head_dim..][..head_dim];
                    let v_row = &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                    online_update(
                        &mut m_run,
                        &mut l_run,
                        acc,
                        dot_f32(q_row, k_row) * scale,
                        v_row,
                    );
                }
                if l_run > 0.0 {
                    let inv = l_run.recip();
                    for x in acc.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }
        return Ok((
            out,
            SolAttn2Stats {
                bypassed_short_seq: true,
                ..SolAttn2Stats::default()
            },
        ));
    }

    // Optional normalized FWHT rotation on Q and K (orthogonal -> preserves Q K^T).
    let use_fwht = cfg.hadamard_rotate && head_dim.is_power_of_two();
    let mut q_work = if use_fwht { q.to_vec() } else { Vec::new() };
    let mut k_work = if use_fwht { k.to_vec() } else { Vec::new() };
    if use_fwht {
        for qi in 0..seq_len {
            for h in 0..n_heads {
                let off = qi * q_stride + h * head_dim;
                fwht_inplace(&mut q_work[off..off + head_dim])?;
            }
        }
        for ki in 0..seq_len {
            for kvh in 0..n_kv_heads {
                let off = ki * kv_stride + kvh * head_dim;
                fwht_inplace(&mut k_work[off..off + head_dim])?;
            }
        }
    }
    let q_ref = if use_fwht { &q_work } else { q };
    let k_ref = if use_fwht { &k_work } else { k };

    let bq = cfg.block_q.max(1);
    let bk = cfg.block_k.max(1);
    let num_qb = seq_len.div_ceil(bq);
    let num_kb = seq_len.div_ceil(bk);

    let mut total_blocks = 0usize;
    let mut exact_blocks = 0usize;
    let mut approx_blocks = 0usize;
    let mut k_bar = vec![0.0f32; num_kb * head_dim];
    let mut v_bar = vec![0.0f32; num_kb * head_dim];
    let mut kb_lens = vec![0usize; num_kb];

    for h in 0..n_heads {
        let kvh = h / gqa;
        // Pool K_bar_j = Mean(K_j) and V_bar_j = Mean(V_j).
        for jb in 0..num_kb {
            let k_start = jb * bk;
            let k_end = (k_start + bk).min(seq_len);
            let len = k_end - k_start;
            kb_lens[jb] = len;
            let inv = (len as f32).recip();
            let kb_dst = &mut k_bar[jb * head_dim..(jb + 1) * head_dim];
            let vb_dst = &mut v_bar[jb * head_dim..(jb + 1) * head_dim];
            kb_dst.fill(0.0);
            vb_dst.fill(0.0);
            for ki in k_start..k_end {
                let kr = &k_ref[ki * kv_stride + kvh * head_dim..][..head_dim];
                let vr = &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                for d in 0..head_dim {
                    kb_dst[d] += kr[d];
                    vb_dst[d] += vr[d];
                }
            }
            for d in 0..head_dim {
                kb_dst[d] *= inv;
                vb_dst[d] *= inv;
            }
        }

        // Process query blocks with dynamic cutoff tau_i = mu_i + beta * sigma_i.
        let mut s_hat = vec![0.0f32; num_kb];
        let mut scores_buf = vec![0.0f32; bk];
        for ib in 0..num_qb {
            let q_start = ib * bq;
            let q_end = (q_start + bq).min(seq_len);
            let q_len = q_end - q_start;
            for (jb, sh) in s_hat.iter_mut().enumerate() {
                let kb_row = &k_bar[jb * head_dim..(jb + 1) * head_dim];
                let mut sum = 0.0f32;
                for qi in q_start..q_end {
                    let q_row = &q_ref[qi * q_stride + h * head_dim..][..head_dim];
                    sum += dot_f32(q_row, kb_row) * scale;
                }
                *sh = sum / (q_len as f32);
            }
            let mu = s_hat.iter().sum::<f32>() / (num_kb as f32);
            let var = s_hat.iter().map(|&s| (s - mu) * (s - mu)).sum::<f32>() / (num_kb as f32);
            let sigma = var.sqrt();
            let tau = mu + cfg.beta * sigma;

            for qi in q_start..q_end {
                let q_row = &q_ref[qi * q_stride + h * head_dim..][..head_dim];
                let mut m_run = f32::NEG_INFINITY;
                let mut l_run = 0.0f32;
                let acc = &mut out[qi * q_stride + h * head_dim..][..head_dim];

                for (jb, &s_h) in s_hat.iter().enumerate() {
                    let k_start = jb * bk;
                    let k_len = kb_lens[jb];
                    let kb_row = &k_bar[jb * head_dim..(jb + 1) * head_dim];
                    let s_tilde = dot_f32(q_row, kb_row) * scale;
                    if qi == q_start {
                        total_blocks += 1;
                    }
                    if s_h <= tau {
                        // O(1) pooled approximation for unselected KV block.
                        if qi == q_start {
                            approx_blocks += 1;
                        }
                        let vb_row = &v_bar[jb * head_dim..(jb + 1) * head_dim];
                        let approx_logit = s_tilde + (k_len as f32).ln();
                        online_update(&mut m_run, &mut l_run, acc, approx_logit, vb_row);
                    } else {
                        if qi == q_start {
                            exact_blocks += 1;
                        }
                        match cfg.quant_mode {
                            SolAttn2QuantMode::Fp16Exact => {
                                for off in 0..k_len {
                                    let ki = k_start + off;
                                    let k_row =
                                        &k_ref[ki * kv_stride + kvh * head_dim..][..head_dim];
                                    let v_row = &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                                    online_update(
                                        &mut m_run,
                                        &mut l_run,
                                        acc,
                                        dot_f32(q_row, k_row) * scale,
                                        v_row,
                                    );
                                }
                            }
                            SolAttn2QuantMode::Int8Residual => {
                                // Approximation-as-smoothing: center residual on s_tilde.
                                for (off, slot) in scores_buf[..k_len].iter_mut().enumerate() {
                                    let ki = k_start + off;
                                    let k_row =
                                        &k_ref[ki * kv_stride + kvh * head_dim..][..head_dim];
                                    *slot = dot_f32(q_row, k_row) * scale - s_tilde;
                                }
                                quant_dequant_int8_slice(&mut scores_buf[..k_len]);
                                for (off, &res) in scores_buf[..k_len].iter().enumerate() {
                                    let ki = k_start + off;
                                    let v_row = &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                                    online_update(
                                        &mut m_run,
                                        &mut l_run,
                                        acc,
                                        s_tilde + res,
                                        v_row,
                                    );
                                }
                            }
                            SolAttn2QuantMode::Nvfp4SolExp => {
                                for (off, slot) in scores_buf[..k_len].iter_mut().enumerate() {
                                    let ki = k_start + off;
                                    let k_row =
                                        &k_ref[ki * kv_stride + kvh * head_dim..][..head_dim];
                                    *slot = dot_f32(q_row, k_row) * scale;
                                }
                                let block_max_log2 = scores_buf[..k_len]
                                    .iter()
                                    .map(|&s| s * SOL_EXP_LOG2_E)
                                    .fold(f32::NEG_INFINITY, f32::max);
                                let m_new = m_run.max(block_max_log2 / SOL_EXP_LOG2_E);
                                let b_log2 = m_new * SOL_EXP_LOG2_E;
                                let alpha = (m_run - m_new).exp();
                                for a in acc.iter_mut() {
                                    *a *= alpha;
                                }
                                l_run *= alpha;
                                for g_start in (0..k_len).step_by(SOL_EXP_GROUP_SIZE) {
                                    let g_end = (g_start + SOL_EXP_GROUP_SIZE).min(k_len);
                                    let g_max = scores_buf[g_start..g_end]
                                        .iter()
                                        .map(|&s| (s - s_tilde) * SOL_EXP_LOG2_E)
                                        .fold(f32::NEG_INFINITY, f32::max);
                                    let m_bar_g = g_max + s_tilde * SOL_EXP_LOG2_E - b_log2;
                                    let (s_byte, exp_int, _) = ue4m3_encode_group_scale(m_bar_g);
                                    let beta =
                                        sol_exp_folded_intercept(s_tilde, b_log2, exp_int as f32);
                                    let g_scale = ue4m3_decode_scale(s_byte);
                                    for (rel, &score) in
                                        scores_buf[g_start..g_end].iter().enumerate()
                                    {
                                        let u = beta
                                            + SOL_EXP_ALPHA * (score - s_tilde) * SOL_EXP_LOG2_E;
                                        let code = pack_sol_exp_e4m3_subnormal(u);
                                        let p = sol_exp_decode_prob_e2m1(code) * g_scale;
                                        let ki = k_start + g_start + rel;
                                        let v_row =
                                            &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                                        for (a, &vv) in acc.iter_mut().zip(v_row.iter()) {
                                            *a += p * vv;
                                        }
                                        l_run += p;
                                    }
                                }
                                m_run = m_new;
                            }
                        }
                    }
                }
                if l_run > 0.0 {
                    let inv = l_run.recip();
                    for x in acc.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }
    }

    let sparsity = if total_blocks == 0 {
        0.0
    } else {
        approx_blocks as f64 / total_blocks as f64
    };
    Ok((
        out,
        SolAttn2Stats {
            total_blocks,
            exact_blocks,
            approx_blocks,
            sparsity,
            bypassed_short_seq: false,
        },
    ))
}

/// Keep-or-drop block-sparse baseline sharing the exact same dynamic routing threshold `tau_i`
/// (dropping unselected KV blocks instead of folding pooled `(K_bar, V_bar)`).
#[allow(clippy::too_many_arguments)]
pub fn block_sparse_keep_or_drop_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    cfg: &SolAttn2Config,
) -> Result<Vec<f32>> {
    let gqa = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let bq = cfg.block_q.max(1);
    let bk = cfg.block_k.max(1);
    let num_qb = seq_len.div_ceil(bq);
    let num_kb = seq_len.div_ceil(bk);
    let mut out = vec![0.0f32; q.len()];
    let mut k_bar = vec![0.0f32; num_kb * head_dim];
    let mut s_hat = vec![0.0f32; num_kb];

    for h in 0..n_heads {
        let kvh = h / gqa;
        for jb in 0..num_kb {
            let k_start = jb * bk;
            let k_end = (k_start + bk).min(seq_len);
            let inv = ((k_end - k_start) as f32).recip();
            let dst = &mut k_bar[jb * head_dim..(jb + 1) * head_dim];
            dst.fill(0.0);
            for ki in k_start..k_end {
                let kr = &k[ki * kv_stride + kvh * head_dim..][..head_dim];
                for d in 0..head_dim {
                    dst[d] += kr[d];
                }
            }
            for x in dst.iter_mut() {
                *x *= inv;
            }
        }
        for ib in 0..num_qb {
            let q_start = ib * bq;
            let q_end = (q_start + bq).min(seq_len);
            for (jb, sh) in s_hat.iter_mut().enumerate() {
                let kb_row = &k_bar[jb * head_dim..(jb + 1) * head_dim];
                let mut sum = 0.0f32;
                for qi in q_start..q_end {
                    sum += dot_f32(&q[qi * q_stride + h * head_dim..][..head_dim], kb_row) * scale;
                }
                *sh = sum / ((q_end - q_start) as f32);
            }
            let mu = s_hat.iter().sum::<f32>() / (num_kb as f32);
            let sigma =
                (s_hat.iter().map(|&s| (s - mu) * (s - mu)).sum::<f32>() / (num_kb as f32)).sqrt();
            let tau = mu + cfg.beta * sigma;

            for qi in q_start..q_end {
                let q_row = &q[qi * q_stride + h * head_dim..][..head_dim];
                let mut m_run = f32::NEG_INFINITY;
                let mut l_run = 0.0f32;
                let acc = &mut out[qi * q_stride + h * head_dim..][..head_dim];
                for (jb, &s_h) in s_hat.iter().enumerate() {
                    if s_h <= tau {
                        continue;
                    }
                    let k_start = jb * bk;
                    let k_end = (k_start + bk).min(seq_len);
                    for ki in k_start..k_end {
                        let k_row = &k[ki * kv_stride + kvh * head_dim..][..head_dim];
                        let v_row = &v[ki * kv_stride + kvh * head_dim..][..head_dim];
                        online_update(
                            &mut m_run,
                            &mut l_run,
                            acc,
                            dot_f32(q_row, k_row) * scale,
                            v_row,
                        );
                    }
                }
                if l_run > 0.0 {
                    let inv = l_run.recip();
                    for x in acc.iter_mut() {
                        *x *= inv;
                    }
                }
            }
        }
    }
    Ok(out)
}
