use crate::models::arch::packed_moe::{HostMoeLayout, HostSpilledMoeProj};
use dubu_core::core::DType;
use dubu_core::core::quant::dequantize_row;
use dubu_core::core::rowquad::fwht_blocks32;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[cfg(target_arch = "x86_64")]
use super::has_avx2_fma_f16c;
use super::quant_dot::{
    dot_f32_row_mtok, dot_f32_slice_mtok, dot_q4_0_raw_row_mtok_portable,
    dot_q8_0_raw_row_mtok_portable, dot_q8_0_row_mtok,
};
#[cfg(target_arch = "x86_64")]
use super::quant_dot::{
    dot_q4_0_raw_row_mtok_avx2, dot_q8_0_raw_row_mtok_avx2, dot_q8_0_raw_row_mtok_avx512f,
};
#[cfg(target_arch = "aarch64")]
use super::quant_dot::{
    dot_q8_0_raw_row_mtok_neon, dot_q8_0_raw_row_mtok_neon_dotprod, quantize_x_q8_block32,
};
#[cfg(target_arch = "aarch64")]
use super::uprog::eval_uprog24_rowquad_mtok_neon;
#[cfg(target_arch = "x86_64")]
use super::uprog::{
    eval_u2_i8_rowquad_mtok_avx2, eval_u3_sliced_rowquad_mtok_avx2, eval_uprog24_rowquad_mtok_avx2,
    eval_uprog24_rowquad_mtok_avx512f,
};
use super::uprog::{
    eval_u2_i8_rowquad_mtok_portable, eval_u3_sliced_rowquad_mtok_portable,
    eval_uprog24_rowquad_mtok_portable,
};
use super::{ACT_KIND_GEGLU, has_avx2_fma, has_avx512f, moe_act_apply, supports_trio};
#[cfg(target_arch = "aarch64")]
use super::{has_neon, has_neon_dotprod};

// ---------------------------------------------------------------------------
// Expert matrix-vector dispatchers (single-token & grouped M-token in 1..=4)
// ---------------------------------------------------------------------------

pub(super) fn eval_expert_matvec_mtok<const M: usize>(
    proj: &HostSpilledMoeProj,
    exp_id: usize,
    xs: &[&[f32]; M],
    out_rm: &mut [f32],
) {
    let ne = proj.n_experts.max(1);
    let e = exp_id.min(ne - 1);
    let rows = proj.rows_per_expert;
    let cols = proj.cols;
    debug_assert_eq!(out_rm.len(), rows * M);

    match proj.layout {
        HostMoeLayout::F32 => {
            let plane = &proj.planes[0];
            let exp_stride = plane.len() / ne;
            let row_bytes = cols * 4;
            let exp_slice = &plane[e * exp_stride..];
            out_rm
                .par_chunks_mut(M)
                .with_min_len(16)
                .enumerate()
                .for_each(|(r, dst)| {
                    let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                    dot_f32_row_mtok::<M>(row, xs, dst);
                });
        }
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            let qs_plane = &proj.planes[0];
            let sc_plane = &proj.planes[1];
            let qs_exp_stride = qs_plane.len() / ne;
            let sc_exp_stride = sc_plane.len() / ne;
            let qs_row_bytes = qs_row_stride_u32 * 4;
            let sc_row_bytes = scales_per_row_u32 * 4;
            let qs_exp = &qs_plane[e * qs_exp_stride..];
            let sc_exp = &sc_plane[e * sc_exp_stride..];
            #[cfg(target_arch = "aarch64")]
            let x_q8_owned: Option<(Vec<Vec<i8>>, Vec<Vec<f32>>)> = if has_neon_dotprod() {
                let mut qs_v = Vec::with_capacity(M);
                let mut sc_v = Vec::with_capacity(M);
                for j in 0..M {
                    let mut q = Vec::new();
                    let mut s = Vec::new();
                    quantize_x_q8_block32(xs[j], &mut q, &mut s);
                    qs_v.push(q);
                    sc_v.push(s);
                }
                Some((qs_v, sc_v))
            } else {
                None
            };
            #[cfg(target_arch = "aarch64")]
            let x_q8_refs: Option<([&[i8]; M], [&[f32]; M])> =
                x_q8_owned.as_ref().map(|(qv, sv)| {
                    let qr: [&[i8]; M] = std::array::from_fn(|j| qv[j].as_slice());
                    let sr: [&[f32]; M] = std::array::from_fn(|j| sv[j].as_slice());
                    (qr, sr)
                });
            #[cfg(not(target_arch = "aarch64"))]
            let x_q8_refs: Option<([&[i8]; M], [&[f32]; M])> = None;

            out_rm
                .par_chunks_mut(M)
                .with_min_len(16)
                .enumerate()
                .for_each(|(r, dst)| {
                    let qs_row = &qs_exp[r * qs_row_bytes..r * qs_row_bytes + cols];
                    let sc_row = &sc_exp[r * sc_row_bytes..r * sc_row_bytes + (cols / 32) * 2];
                    let opt = x_q8_refs.as_ref().map(|(qr, sr)| (qr, sr));
                    dot_q8_0_row_mtok::<M>(qs_row, sc_row, xs, opt, dst);
                });
        }
        HostMoeLayout::UProg24 => {
            let bpr = cols / 32;
            let hi_plane = &proj.planes[0];
            let lo_plane = &proj.planes[1];
            let sc_plane = &proj.planes[2];
            let bp_exp_stride = hi_plane.len() / ne;
            let lo_exp_stride = lo_plane.len() / ne;
            let sc_exp_stride = sc_plane.len() / ne;
            let hi_exp = &hi_plane[e * bp_exp_stride..];
            let lo_exp = &lo_plane[e * lo_exp_stride..];
            let sc_exp = &sc_plane[e * sc_exp_stride..];
            let use_avx512 = has_avx512f();
            let use_avx2 = !use_avx512 && has_avx2_fma();
            out_rm
                .par_chunks_mut(4 * M)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len() / M;
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx512 {
                            // SAFETY: runtime checked AVX-512F; `supports_proj` validated bounds.
                            unsafe {
                                eval_uprog24_rowquad_mtok_avx512f::<M>(
                                    hi_exp, lo_exp, sc_exp, bpr, rq, valid, xs, chunk,
                                );
                            }
                            return;
                        }
                        if use_avx2 {
                            // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                            unsafe {
                                eval_uprog24_rowquad_mtok_avx2::<M>(
                                    hi_exp, lo_exp, sc_exp, bpr, rq, valid, xs, chunk,
                                );
                            }
                            return;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        let _ = (use_avx512, use_avx2);
                        // SAFETY: Baseline ARMv8-A NEON is always available on aarch64.
                        unsafe {
                            eval_uprog24_rowquad_mtok_neon::<M>(
                                hi_exp, lo_exp, sc_exp, bpr, rq, valid, xs, chunk,
                            );
                        }
                        return;
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = (use_avx512, use_avx2);
                        eval_uprog24_rowquad_mtok_portable::<M>(
                            hi_exp, lo_exp, sc_exp, bpr, rq, valid, xs, chunk,
                        );
                    }
                });
        }
        HostMoeLayout::U3Sliced => {
            let bpr = cols / 32;
            let b2_plane = &proj.planes[0];
            let b1_plane = &proj.planes[1];
            let sc_plane = &proj.planes[2];
            let b2_exp_stride = b2_plane.len() / ne;
            let b1_exp_stride = b1_plane.len() / ne;
            let sc_exp_stride = sc_plane.len() / ne;
            let b2_exp = &b2_plane[e * b2_exp_stride..];
            let b1_exp = &b1_plane[e * b1_exp_stride..];
            let sc_exp = &sc_plane[e * sc_exp_stride..];
            let use_avx2 = has_avx2_fma();
            out_rm
                .par_chunks_mut(4 * M)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len() / M;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                        unsafe {
                            eval_u3_sliced_rowquad_mtok_avx2::<M>(
                                b2_exp, b1_exp, sc_exp, bpr, rq, valid, xs, chunk,
                            );
                        }
                        return;
                    }
                    let _ = use_avx2;
                    eval_u3_sliced_rowquad_mtok_portable::<M>(
                        b2_exp, b1_exp, sc_exp, bpr, rq, valid, xs, chunk,
                    );
                });
        }
        HostMoeLayout::U2I8 => {
            let bpr = cols / 32;
            let b2_plane = &proj.planes[0];
            let sc_plane = &proj.planes[1];
            let b2_exp_stride = b2_plane.len() / ne;
            let sc_exp_stride = sc_plane.len() / ne;
            let b2_exp = &b2_plane[e * b2_exp_stride..];
            let sc_exp = &sc_plane[e * sc_exp_stride..];
            let use_avx2 = has_avx2_fma();
            out_rm
                .par_chunks_mut(4 * M)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len() / M;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                        unsafe {
                            eval_u2_i8_rowquad_mtok_avx2::<M>(
                                b2_exp, sc_exp, bpr, rq, valid, xs, chunk,
                            );
                        }
                        return;
                    }
                    let _ = use_avx2;
                    eval_u2_i8_rowquad_mtok_portable::<M>(
                        b2_exp, sc_exp, bpr, rq, valid, xs, chunk,
                    );
                });
        }
        HostMoeLayout::GgmlRaw { dtype } => {
            let plane = &proj.planes[0];
            let exp_stride = plane.len() / ne;
            let row_bytes = dtype.row_bytes(cols).expect("validated dtype row_bytes");
            let exp_slice = &plane[e * exp_stride..];
            match dtype {
                DType::F32 => {
                    out_rm
                        .par_chunks_mut(M)
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            dot_f32_row_mtok::<M>(row, xs, dst);
                        });
                }
                DType::Q8_0 => {
                    #[cfg(target_arch = "aarch64")]
                    let x_q8_owned: Option<(Vec<Vec<i8>>, Vec<Vec<f32>>)> = if has_neon_dotprod() {
                        let mut qs_v = Vec::with_capacity(M);
                        let mut sc_v = Vec::with_capacity(M);
                        for j in 0..M {
                            let mut q = Vec::new();
                            let mut s = Vec::new();
                            quantize_x_q8_block32(xs[j], &mut q, &mut s);
                            qs_v.push(q);
                            sc_v.push(s);
                        }
                        Some((qs_v, sc_v))
                    } else {
                        None
                    };
                    #[cfg(target_arch = "aarch64")]
                    let x_q8_refs: Option<([&[i8]; M], [&[f32]; M])> =
                        x_q8_owned.as_ref().map(|(qv, sv)| {
                            let qr: [&[i8]; M] = std::array::from_fn(|j| qv[j].as_slice());
                            let sr: [&[f32]; M] = std::array::from_fn(|j| sv[j].as_slice());
                            (qr, sr)
                        });
                    out_rm
                        .par_chunks_mut(M)
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            #[cfg(target_arch = "x86_64")]
                            {
                                if has_avx512f() {
                                    // SAFETY: runtime checked AVX-512F.
                                    unsafe { dot_q8_0_raw_row_mtok_avx512f::<M>(row, xs, dst) };
                                    return;
                                }
                                if has_avx2_fma_f16c() {
                                    // SAFETY: runtime checked AVX2 + FMA + F16C.
                                    unsafe { dot_q8_0_raw_row_mtok_avx2::<M>(row, xs, dst) };
                                    return;
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                if has_neon_dotprod()
                                    && let Some((qr, sr)) = x_q8_refs.as_ref()
                                {
                                    // SAFETY: runtime checked NEON + DotProd.
                                    unsafe {
                                        dot_q8_0_raw_row_mtok_neon_dotprod::<M>(row, qr, sr, dst)
                                    };
                                    return;
                                }
                                if has_neon() {
                                    // SAFETY: runtime checked NEON.
                                    unsafe { dot_q8_0_raw_row_mtok_neon::<M>(row, xs, dst) };
                                    return;
                                }
                            }
                            dot_q8_0_raw_row_mtok_portable::<M>(row, xs, dst);
                        });
                }
                DType::Q4_0 => {
                    out_rm
                        .par_chunks_mut(M)
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            #[cfg(target_arch = "x86_64")]
                            if has_avx2_fma_f16c() {
                                // SAFETY: runtime checked AVX2 + FMA + F16C.
                                unsafe { dot_q4_0_raw_row_mtok_avx2::<M>(row, xs, dst) };
                                return;
                            }
                            dot_q4_0_raw_row_mtok_portable::<M>(row, xs, dst);
                        });
                }
                _ => {
                    out_rm
                        .par_chunks_mut(M)
                        .with_min_len(8)
                        .enumerate()
                        .for_each_init(
                            || vec![0.0f32; cols],
                            |tmp, (r, dst)| {
                                let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                                if dequantize_row(dtype, row, tmp).is_ok() {
                                    dot_f32_slice_mtok::<M>(tmp, xs, dst);
                                } else {
                                    dst.fill(0.0);
                                }
                            },
                        );
                }
            }
        }
    }
}

#[inline]
pub(super) fn eval_expert_matvec(
    proj: &HostSpilledMoeProj,
    exp_id: usize,
    x: &[f32],
    out: &mut [f32],
) {
    eval_expert_matvec_mtok::<1>(proj, exp_id, &[x], out);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_expert_chunk_mtok<const M: usize>(
    gate: &HostSpilledMoeProj,
    up: &HostSpilledMoeProj,
    down: &HostSpilledMoeProj,
    x: &[f32],
    x_rot: Option<&[f32]>,
    exp_id: usize,
    chunk: &[(usize, usize, f32)],
    in_dim: usize,
    d_ff: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
    down_needs_fwht: bool,
) -> Vec<(usize, Vec<f32>)> {
    debug_assert_eq!(chunk.len(), M);
    let xs_g: [&[f32]; M] = std::array::from_fn(|j| {
        let t = chunk[j].0;
        if gate.layout.expects_fwht_input()
            && let Some(r) = x_rot
        {
            &r[t * in_dim..(t + 1) * in_dim]
        } else {
            &x[t * in_dim..(t + 1) * in_dim]
        }
    });
    let xs_u: [&[f32]; M] = std::array::from_fn(|j| {
        let t = chunk[j].0;
        if up.layout.expects_fwht_input()
            && let Some(r) = x_rot
        {
            &r[t * in_dim..(t + 1) * in_dim]
        } else {
            &x[t * in_dim..(t + 1) * in_dim]
        }
    });

    let mut up_rm = vec![0.0f32; d_ff * M];
    let mut act_toks: Vec<Vec<f32>> = (0..M).map(|_| vec![0.0f32; d_ff]).collect();
    if act_kind == 4 {
        eval_expert_matvec_mtok::<M>(up, exp_id, &xs_u, &mut up_rm);
        for r in 0..d_ff {
            for j in 0..M {
                act_toks[j][r] = moe_act_apply(0.0, up_rm[r * M + j], p0, p1, act_kind);
            }
        }
    } else {
        let mut gate_rm = vec![0.0f32; d_ff * M];
        eval_expert_matvec_mtok::<M>(gate, exp_id, &xs_g, &mut gate_rm);
        eval_expert_matvec_mtok::<M>(up, exp_id, &xs_u, &mut up_rm);
        for r in 0..d_ff {
            for j in 0..M {
                act_toks[j][r] =
                    moe_act_apply(gate_rm[r * M + j], up_rm[r * M + j], p0, p1, act_kind);
            }
        }
    }

    if down_needs_fwht {
        for act in &mut act_toks {
            let _ = fwht_blocks32(act);
        }
    }

    let xs_d: [&[f32]; M] = std::array::from_fn(|j| act_toks[j].as_slice());
    let mut down_rm = vec![0.0f32; in_dim * M];
    eval_expert_matvec_mtok::<M>(down, exp_id, &xs_d, &mut down_rm);

    (0..M)
        .map(|j| {
            let (_t, slot_global, w) = chunk[j];
            let mut slot_out = vec![0.0f32; in_dim];
            for c in 0..in_dim {
                slot_out[c] = down_rm[c * M + j] * w;
            }
            (slot_global, slot_out)
        })
        .collect()
}

/// Evaluate a host-spilled MoE layer directly in host RAM using Rayon + SIMD.
///
/// For `batch == 1`, takes the zero-grouping fast path. For `batch > 1`, groups
/// active `(token, slot, weight)` entries by `expert_id` and evaluates each
/// expert's rows/row-quads once per chunk of up to 4 tokens, cutting DRAM weight
/// traffic by up to 4x on batched decode / prefill. Outputs are accumulated
/// deterministically per `(token, slot)`.
/// Returns `None` if any projection layout, activation code, or shape is unsupported.
#[allow(clippy::too_many_arguments)]
pub fn try_eval_host_spilled_moe_cpu(
    gate: &HostSpilledMoeProj,
    up: &HostSpilledMoeProj,
    down: &HostSpilledMoeProj,
    x: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    batch: usize,
    in_dim: usize,
    d_ff: usize,
    k: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
) -> Option<Vec<f32>> {
    if batch == 0 || k == 0 || in_dim == 0 || d_ff == 0 {
        return None;
    }
    if act_kind > ACT_KIND_GEGLU {
        return None;
    }
    if !supports_trio(gate, up, down) {
        return None;
    }
    if gate.cols != in_dim
        || up.cols != in_dim
        || gate.rows_per_expert != d_ff
        || up.rows_per_expert != d_ff
        || down.cols != d_ff
        || down.rows_per_expert != in_dim
        || gate.n_experts != up.n_experts
        || gate.n_experts != down.n_experts
    {
        return None;
    }
    let batch_in_dim = batch.checked_mul(in_dim)?;
    let batch_k = batch.checked_mul(k)?;
    if x.len() < batch_in_dim || top_idx.len() < batch_k || top_w.len() < batch_k {
        return None;
    }

    let stage1_needs_fwht = gate.layout.expects_fwht_input() || up.layout.expects_fwht_input();
    let down_needs_fwht = down.layout.expects_fwht_input();
    let x_rot = if stage1_needs_fwht {
        let mut r = x[..batch_in_dim].to_vec();
        fwht_blocks32(&mut r).ok()?;
        Some(r)
    } else {
        None
    };

    let n_experts = gate.n_experts;
    let n_slots = batch_k;

    // Zero-grouping fast path for single-token decode.
    if batch == 1 {
        let x_raw_t = &x[..in_dim];
        let x_rot_t = x_rot.as_deref();
        let slot_outputs: Vec<Vec<f32>> = (0..k)
            .into_par_iter()
            .map(|s| {
                let w = top_w[s];
                let mut slot_out = vec![0.0f32; in_dim];
                if w == 0.0f32 {
                    return slot_out;
                }
                let exp_id = (top_idx[s] as usize).min(n_experts - 1);
                let x_g = if gate.layout.expects_fwht_input() {
                    x_rot_t.unwrap_or(x_raw_t)
                } else {
                    x_raw_t
                };
                let x_u = if up.layout.expects_fwht_input() {
                    x_rot_t.unwrap_or(x_raw_t)
                } else {
                    x_raw_t
                };

                let mut up_buf = vec![0.0f32; d_ff];
                let mut act_buf = vec![0.0f32; d_ff];
                if act_kind == 4 {
                    eval_expert_matvec(up, exp_id, x_u, &mut up_buf);
                    for j in 0..d_ff {
                        act_buf[j] = moe_act_apply(0.0, up_buf[j], p0, p1, act_kind);
                    }
                } else {
                    let mut gate_buf = vec![0.0f32; d_ff];
                    eval_expert_matvec(gate, exp_id, x_g, &mut gate_buf);
                    eval_expert_matvec(up, exp_id, x_u, &mut up_buf);
                    for j in 0..d_ff {
                        act_buf[j] = moe_act_apply(gate_buf[j], up_buf[j], p0, p1, act_kind);
                    }
                }

                if down_needs_fwht {
                    let _ = fwht_blocks32(&mut act_buf);
                }
                eval_expert_matvec(down, exp_id, &act_buf, &mut slot_out);
                for v in &mut slot_out {
                    *v *= w;
                }
                slot_out
            })
            .collect();

        let mut out = vec![0.0f32; in_dim];
        for src in &slot_outputs {
            for c in 0..in_dim {
                out[c] += src[c];
            }
        }
        return Some(out);
    }

    // Grouped multi-token expert batching: group active `(token, slot_global, weight)` by `expert_id`.
    let mut groups: BTreeMap<usize, Vec<(usize, usize, f32)>> = BTreeMap::new();
    for t in 0..batch {
        for s in 0..k {
            let slot_global = t * k + s;
            let w = top_w[slot_global];
            if w == 0.0f32 {
                continue;
            }
            let exp_id = (top_idx[slot_global] as usize).min(n_experts - 1);
            groups.entry(exp_id).or_default().push((t, slot_global, w));
        }
    }

    let mut work_chunks: Vec<(usize, &[(usize, usize, f32)])> = Vec::new();
    for (&exp_id, entries) in &groups {
        let mut c = 0usize;
        while c < entries.len() {
            let end = (c + 4).min(entries.len());
            work_chunks.push((exp_id, &entries[c..end]));
            c = end;
        }
    }

    let chunk_results: Vec<Vec<(usize, Vec<f32>)>> = work_chunks
        .into_par_iter()
        .map(|(exp_id, tok_chunk)| match tok_chunk.len() {
            1 => eval_expert_chunk_mtok::<1>(
                gate,
                up,
                down,
                x,
                x_rot.as_deref(),
                exp_id,
                tok_chunk,
                in_dim,
                d_ff,
                act_kind,
                p0,
                p1,
                down_needs_fwht,
            ),
            2 => eval_expert_chunk_mtok::<2>(
                gate,
                up,
                down,
                x,
                x_rot.as_deref(),
                exp_id,
                tok_chunk,
                in_dim,
                d_ff,
                act_kind,
                p0,
                p1,
                down_needs_fwht,
            ),
            3 => eval_expert_chunk_mtok::<3>(
                gate,
                up,
                down,
                x,
                x_rot.as_deref(),
                exp_id,
                tok_chunk,
                in_dim,
                d_ff,
                act_kind,
                p0,
                p1,
                down_needs_fwht,
            ),
            _ => eval_expert_chunk_mtok::<4>(
                gate,
                up,
                down,
                x,
                x_rot.as_deref(),
                exp_id,
                tok_chunk,
                in_dim,
                d_ff,
                act_kind,
                p0,
                p1,
                down_needs_fwht,
            ),
        })
        .collect();

    let mut slot_outputs: Vec<Option<Vec<f32>>> = vec![None; n_slots];
    for res in chunk_results {
        for (slot_global, vec) in res {
            slot_outputs[slot_global] = Some(vec);
        }
    }

    // Deterministic accumulation order across `(token, slot)`.
    let mut out = vec![0.0f32; batch_in_dim];
    for t in 0..batch {
        let dst = &mut out[t * in_dim..(t + 1) * in_dim];
        for s in 0..k {
            if let Some(src) = &slot_outputs[t * k + s] {
                for c in 0..in_dim {
                    dst[c] += src[c];
                }
            }
        }
    }
    Some(out)
}
