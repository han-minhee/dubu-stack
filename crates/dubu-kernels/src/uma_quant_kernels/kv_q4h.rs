#[allow(unused_imports)]
use super::bf16::*;
#[allow(unused_imports)]
use super::formats_gemv::*;
#[allow(unused_imports)]
use super::fwht::*;
#[allow(unused_imports)]
use super::uma_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemm::*;
#[allow(unused_imports)]
use super::uprog24_gemv::*;

use crate::backend::{GpuBuffer, UmaDevice};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

#[allow(unused_imports)]
use super::*;

// ============================================================================
// Hack 8: KV_Q4_H Barrier-Free Single-Plane Hadamard 4-Bit FlashAttention
// ============================================================================

#[cube]
pub(super) fn read_kv_q4h_elem(
    cache: &[u32],
    row_base: usize,
    scale_words: usize,
    d: usize,
) -> f32 {
    let blk = d / 32usize;
    let in_blk = d % 32usize;
    let s_word = cache[row_base + blk / 4usize];
    let s = unpack_ue5m3(s_word >> (((blk % 4usize) * 8usize) as u32));
    let byte_idx = in_blk % 16usize;
    let q_word = cache[row_base + scale_words + blk * 4usize + byte_idx / 4usize];
    let byte = (q_word >> (((byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
    let nib = select(in_blk < 16usize, byte & 0x0Fu32, byte >> 4u32);
    s * (u4_to_f32_magic(nib) - 8.0f32)
}

/// Barrier-free single-plane online-softmax FlashAttention decode over `KV_Q4_H` (4-bit UE5M3 Hadamard).
///
/// Uses `CubeDim::new_1d(plane_dim)` (1 plane per `(batch, head)` -> ZERO `sync_cube()` barriers!).
/// Supports `head_dim` multiples of 32 up to 512, optional sliding window, and optional attention sinks.
/// Expects `q_rot` already Hadamard-rotated per 32 elements; writes rotated output to `out`
/// (caller runs `fwht_block32` once on `out` or absorbs inverse FWHT into `O_proj`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_kv_q4h_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }

    for t in t_start..kv_len {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, row_base, scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            sh_acc[dv] =
                sh_acc[dv] * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, dv);
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let inv_l = 1.0f32 / l_i;
    let mut dw = tid;
    while dw < hd {
        out[q_base + dw] = sh_acc[dw] * inv_l;
        dw += pdim;
    }
}

/// Fast register-only GQA-grouped `KV_Q4_H` Split-K Flash-Decoding for `head_dim == 128` on Wave32:
/// loads packed scale word (`1` u32 for all 4 blocks) and packed nibble words ONCE per KV row,
/// sharing across `gqa_grp` (`1, 2, or 4`) query heads with ZERO LDS barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn flash_attention_kv_q4h_split_hd128_gqa_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] gqa_grp: usize,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h0 = (CUBE_POS_Y as usize) * gqa_grp;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let win = window_size as usize;
    let t_min = if win > 0usize && kv_len > win {
        kv_len - win
    } else {
        0usize
    };
    let span = kv_len - t_min;
    let splits_u = n_splits as usize;
    let chunk = span.div_ceil(splits_u);
    let t_start = t_min + sp * chunk;
    let t_end = (t_start + chunk).min(kv_len);

    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let qb0 = (b * nh + h0) * 128usize + tid;
    let qb1 = (b * nh + h1) * 128usize + tid;
    let qb2 = (b * nh + h2) * 128usize + tid;
    let qb3 = (b * nh + h3) * 128usize + tid;

    let q0_0 = q_rot[qb0];
    let q0_1 = q_rot[qb0 + 32usize];
    let q0_2 = q_rot[qb0 + 64usize];
    let q0_3 = q_rot[qb0 + 96usize];

    let q1_0 = if gqa_grp >= 2usize {
        q_rot[qb1]
    } else {
        f32::new(0.0f32)
    };
    let q1_1 = if gqa_grp >= 2usize {
        q_rot[qb1 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q1_2 = if gqa_grp >= 2usize {
        q_rot[qb1 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q1_3 = if gqa_grp >= 2usize {
        q_rot[qb1 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let q2_0 = if gqa_grp >= 4usize {
        q_rot[qb2]
    } else {
        f32::new(0.0f32)
    };
    let q2_1 = if gqa_grp >= 4usize {
        q_rot[qb2 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q2_2 = if gqa_grp >= 4usize {
        q_rot[qb2 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q2_3 = if gqa_grp >= 4usize {
        q_rot[qb2 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let q3_0 = if gqa_grp >= 4usize {
        q_rot[qb3]
    } else {
        f32::new(0.0f32)
    };
    let q3_1 = if gqa_grp >= 4usize {
        q_rot[qb3 + 32usize]
    } else {
        f32::new(0.0f32)
    };
    let q3_2 = if gqa_grp >= 4usize {
        q_rot[qb3 + 64usize]
    } else {
        f32::new(0.0f32)
    };
    let q3_3 = if gqa_grp >= 4usize {
        q_rot[qb3 + 96usize]
    } else {
        f32::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = 0.0f32;
    if has_sinks && sp == 0usize {
        m0 = sinks[h0];
        l0 = 1.0f32;
        if gqa_grp >= 2usize {
            m1 = sinks[h1];
            l1 = 1.0f32;
        }
        if gqa_grp >= 4usize {
            m2 = sinks[h2];
            l2 = 1.0f32;
            m3 = sinks[h3];
            l3 = 1.0f32;
        }
    }

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a0_2 = 0.0f32;
    let mut a0_3 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;
    let mut a1_2 = 0.0f32;
    let mut a1_3 = 0.0f32;
    let mut a2_0 = 0.0f32;
    let mut a2_1 = 0.0f32;
    let mut a2_2 = 0.0f32;
    let mut a2_3 = 0.0f32;
    let mut a3_0 = 0.0f32;
    let mut a3_1 = 0.0f32;
    let mut a3_2 = 0.0f32;
    let mut a3_3 = 0.0f32;

    let byte_idx = tid % 16usize;
    let w_off = 1usize + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = tid < 16usize;

    for t in t_start..t_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let ksw = k_cache[row_base];
        let ks0 = unpack_ue5m3(ksw);
        let ks1 = unpack_ue5m3(ksw >> 8u32);
        let ks2 = unpack_ue5m3(ksw >> 16u32);
        let ks3 = unpack_ue5m3(ksw >> 24u32);

        let kb0 = (k_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
        let kb1 = (k_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
        let kb2 = (k_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
        let kb3 = (k_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

        let kf0 = ks0 * (u4_to_f32_magic(select(is_lo, kb0 & 0xFu32, kb0 >> 4u32)) - 8.0f32);
        let kf1 = ks1 * (u4_to_f32_magic(select(is_lo, kb1 & 0xFu32, kb1 >> 4u32)) - 8.0f32);
        let kf2 = ks2 * (u4_to_f32_magic(select(is_lo, kb2 & 0xFu32, kb2 >> 4u32)) - 8.0f32);
        let kf3 = ks3 * (u4_to_f32_magic(select(is_lo, kb3 & 0xFu32, kb3 >> 4u32)) - 8.0f32);

        let sc0 = plane_sum(fma(q0_0, kf0, fma(q0_1, kf1, fma(q0_2, kf2, q0_3 * kf3)))) * scale;
        let sc1 = if gqa_grp >= 2usize {
            plane_sum(fma(q1_0, kf0, fma(q1_1, kf1, fma(q1_2, kf2, q1_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };
        let sc2 = if gqa_grp >= 4usize {
            plane_sum(fma(q2_0, kf0, fma(q2_1, kf1, fma(q2_2, kf2, q2_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };
        let sc3 = if gqa_grp >= 4usize {
            plane_sum(fma(q3_0, kf0, fma(q3_1, kf1, fma(q3_2, kf2, q3_3 * kf3)))) * scale
        } else {
            f32::new(0.0f32)
        };

        let m0n = f32::max(m0, sc0);
        let al0 = f32::exp(m0 - m0n);
        let p0 = f32::exp(sc0 - m0n);

        let m1n = f32::max(m1, sc1);
        let al1 = f32::exp(m1 - m1n);
        let p1 = f32::exp(sc1 - m1n);

        let m2n = f32::max(m2, sc2);
        let al2 = f32::exp(m2 - m2n);
        let p2 = f32::exp(sc2 - m2n);

        let m3n = f32::max(m3, sc3);
        let al3 = f32::exp(m3 - m3n);
        let p3 = f32::exp(sc3 - m3n);

        let vsw = v_cache[row_base];
        let vs0 = unpack_ue5m3(vsw);
        let vs1 = unpack_ue5m3(vsw >> 8u32);
        let vs2 = unpack_ue5m3(vsw >> 16u32);
        let vs3 = unpack_ue5m3(vsw >> 24u32);

        let vb0 = (v_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
        let vb1 = (v_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
        let vb2 = (v_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
        let vb3 = (v_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

        let vf0 = vs0 * (u4_to_f32_magic(select(is_lo, vb0 & 0xFu32, vb0 >> 4u32)) - 8.0f32);
        let vf1 = vs1 * (u4_to_f32_magic(select(is_lo, vb1 & 0xFu32, vb1 >> 4u32)) - 8.0f32);
        let vf2 = vs2 * (u4_to_f32_magic(select(is_lo, vb2 & 0xFu32, vb2 >> 4u32)) - 8.0f32);
        let vf3 = vs3 * (u4_to_f32_magic(select(is_lo, vb3 & 0xFu32, vb3 >> 4u32)) - 8.0f32);

        a0_0 = fma(p0, vf0, a0_0 * al0);
        a0_1 = fma(p0, vf1, a0_1 * al0);
        a0_2 = fma(p0, vf2, a0_2 * al0);
        a0_3 = fma(p0, vf3, a0_3 * al0);
        l0 = l0 * al0 + p0;
        m0 = m0n;

        if gqa_grp >= 2usize {
            a1_0 = fma(p1, vf0, a1_0 * al1);
            a1_1 = fma(p1, vf1, a1_1 * al1);
            a1_2 = fma(p1, vf2, a1_2 * al1);
            a1_3 = fma(p1, vf3, a1_3 * al1);
            l1 = l1 * al1 + p1;
            m1 = m1n;
        }
        if gqa_grp >= 4usize {
            a2_0 = fma(p2, vf0, a2_0 * al2);
            a2_1 = fma(p2, vf1, a2_1 * al2);
            a2_2 = fma(p2, vf2, a2_2 * al2);
            a2_3 = fma(p2, vf3, a2_3 * al2);
            l2 = l2 * al2 + p2;
            m2 = m2n;
            a3_0 = fma(p3, vf0, a3_0 * al3);
            a3_1 = fma(p3, vf1, a3_1 * al3);
            a3_2 = fma(p3, vf2, a3_2 * al3);
            a3_3 = fma(p3, vf3, a3_3 * al3);
            l3 = l3 * al3 + p3;
            m3 = m3n;
        }
    }

    let out_b0 = ((b * nh + h0) * splits_u + sp) * 128usize + tid;
    partial_out[out_b0] = a0_0;
    partial_out[out_b0 + 32usize] = a0_1;
    partial_out[out_b0 + 64usize] = a0_2;
    partial_out[out_b0 + 96usize] = a0_3;
    if tid == 0usize {
        let ml = ((b * nh + h0) * splits_u + sp) * 2usize;
        partial_ml[ml] = m0;
        partial_ml[ml + 1usize] = l0;
    }
    if gqa_grp >= 2usize {
        let out_b1 = ((b * nh + h1) * splits_u + sp) * 128usize + tid;
        partial_out[out_b1] = a1_0;
        partial_out[out_b1 + 32usize] = a1_1;
        partial_out[out_b1 + 64usize] = a1_2;
        partial_out[out_b1 + 96usize] = a1_3;
        if tid == 0usize {
            let ml = ((b * nh + h1) * splits_u + sp) * 2usize;
            partial_ml[ml] = m1;
            partial_ml[ml + 1usize] = l1;
        }
    }
    if gqa_grp >= 4usize {
        let out_b2 = ((b * nh + h2) * splits_u + sp) * 128usize + tid;
        partial_out[out_b2] = a2_0;
        partial_out[out_b2 + 32usize] = a2_1;
        partial_out[out_b2 + 64usize] = a2_2;
        partial_out[out_b2 + 96usize] = a2_3;
        let out_b3 = ((b * nh + h3) * splits_u + sp) * 128usize + tid;
        partial_out[out_b3] = a3_0;
        partial_out[out_b3 + 32usize] = a3_1;
        partial_out[out_b3 + 64usize] = a3_2;
        partial_out[out_b3 + 96usize] = a3_3;
        if tid == 0usize {
            let ml2 = ((b * nh + h2) * splits_u + sp) * 2usize;
            partial_ml[ml2] = m2;
            partial_ml[ml2 + 1usize] = l2;
            let ml3 = ((b * nh + h3) * splits_u + sp) * 2usize;
            partial_ml[ml3] = m3;
            partial_ml[ml3 + 1usize] = l3;
        }
    }
}

/// Flash-Decoding Split-K partial pass over `KV_Q4_H` (`CubeCount(batch, n_heads, n_splits)`).
/// Supports `head_dim` multiples of 32 up to 512, optional sliding window, and optional attention sinks.
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
#[cube(launch_unchecked)]
pub(super) fn flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] has_sinks: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let t_win_start = if window_size > 0u32 && kv_len > (window_size as usize) {
        kv_len - (window_size as usize)
    } else {
        0usize
    };
    let win_len = kv_len - t_win_start;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = win_len.div_ceil(splits_u);
    let t_start = (t_win_start + sp * chunk).min(kv_len);
    let t_end = (t_start + chunk).min(kv_len);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    if has_sinks && sp == 0usize {
        m_i = sinks[h];
        l_i = f32::new(1.0f32);
    }

    for t in t_start..t_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base =
            ((phys_blk * (block_size as usize) + slot) * nkv + kv_h) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, row_base, scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            sh_acc[dv] =
                sh_acc[dv] * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, dv);
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    let mut dw = tid;
    while dw < hd {
        partial_out[out_base + dw] = sh_acc[dw];
        dw += pdim;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}

/// Flash-Decoding reduction across `n_splits` partials (supports `head_dim` up to 512).
#[cube(launch_unchecked)]
pub(super) fn flash_attention_kv_q4h_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30_f32);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp(m_sp - m_max) * l_sp;
        }
    }

    let o_base = bh * hd;
    let inv_l = 1.0f32 / sum_l;
    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let m_sp = partial_ml[ml_base];
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = f32::exp(m_sp - m_max);
                let p_base = (bh * splits_u + sp) * hd;
                acc += w * partial_out[p_base + d];
            }
        }
        out[o_base + d] = acc * inv_l;
        d += pdim;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    if head_dim == 128 && cube_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
        let gqa = n_heads / n_kv_heads;
        let gqa_grp = if gqa.is_multiple_of(4) {
            4usize
        } else if gqa.is_multiple_of(2) {
            2usize
        } else {
            1usize
        };
        unsafe {
            flash_attention_kv_q4h_split_hd128_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / gqa_grp) as u32, n_splits as u32),
                CubeDim::new_1d(cube_dim),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                q_rot.as_arg(),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                0u32,
                scale,
                n_splits as u32,
                gqa_grp,
                false,
            );
            flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                out_rot.as_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            q_rot.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            0u32,
            scale,
            n_splits as u32,
            false,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Tiled hardware WMMA (`16x16x16` `f16 -> f32`) online-softmax causal prefill attention over `KV_Q4_H` (`head_dim == 128`).
/// Grid: `(batch.div_ceil(32), n_heads, 1)`, CubeDim: `128` (4 wave32s, 32 queries x 32 KV blocks).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn flash_attention_kv_q4h_prefill_wmma_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    scale: f32,
    batch: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 32usize;
    let h = CUBE_POS_Y as usize;

    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let rstride = row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;

    let mut sh_q = Shared::<[f16]>::new_slice(32usize * 136usize);
    // Reused as K[32 x 136] for Q@K^T, then V^T[128 x 40] for P@V.
    let mut sh_kv = Shared::<[f16]>::new_slice(128usize * 40usize);
    let mut sh_o = Shared::<[f32]>::new_slice(32usize * 128usize);
    let mut sh_s = Shared::<[f32]>::new_slice(32usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(32usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_m = Shared::<[f32]>::new_slice(32usize);
    let mut sh_l = Shared::<[f32]>::new_slice(32usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(32usize);

    // Load Q[32 x 128] into sh_q (f16) and initialize sh_o = 0.
    // 128 threads -> 32 elements per thread across 32 * 128 = 4096 elements.
    #[unroll]
    for e in 0..32usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        sh_q[qr * 136usize + qd] = if gb < batch_u {
            f16::cast_from(q_rot[(gb * nh + h) * 128usize + qd])
        } else {
            f16::new(0.0f32)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 32usize {
        sh_m[tid] = f32::new(-1.0e30_f32);
        sh_l[tid] = 0.0f32;
    }
    sync_cube();

    let max_b = if b_base + 31usize < batch_u {
        b_base + 31usize
    } else {
        batch_u - 1usize
    };
    let max_kv = pos_s + max_b + 1usize;

    let qm = p / 2usize;
    let kn = p % 2usize;
    let dn_grp = p % 2usize;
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

    // Thread mapping for dequantizing 32 KV_Q4_H rows (16 rows/pass, 8 threads/row):
    // blk = sub / 2 (0..4, 32 elems/blk), pair = sub % 2 (0..2, 2 packed u32 words -> 16 elems).
    let kv_r_in = tid / 8usize;
    let kv_sub = tid % 8usize;
    let kv_blk = kv_sub / 2usize;
    let kv_pair = kv_sub % 2usize;
    let kv_sc_shift = (kv_blk * 8usize) as u32;
    let kv_w_base = 1usize + kv_blk * 4usize + kv_pair * 2usize;
    let kv_d_lo = kv_blk * 32usize + kv_pair * 8usize;
    let kv_d_hi = kv_blk * 32usize + 16usize + kv_pair * 8usize;

    let mut t_base = 0usize;
    while t_base < max_kv {
        // 1. Cooperatively dequantize K[32 x 128] into sh_kv[tk * 136 + d].
        #[unroll]
        for pass in 0..2usize {
            let tk = pass * 16usize + kv_r_in;
            let kv_pos = t_base + tk;
            let sh_row = tk * 136usize;
            if kv_pos < max_kv {
                let blk_idx = kv_pos / bs;
                let slot = kv_pos % bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * rstride;
                let s = unpack_ue5m3(k_cache[row_base] >> kv_sc_shift);
                let bias_s = -8.0f32 * s;
                #[unroll]
                for wi in 0..2usize {
                    let word = k_cache[row_base + kv_w_base + wi];
                    #[unroll]
                    for bi in 0..4usize {
                        let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                        let nib_l = byte & 0x0Fu32;
                        let nib_h = byte >> 4u32;
                        let e_off = wi * 4usize + bi;
                        sh_kv[sh_row + kv_d_lo + e_off] =
                            f16::cast_from(s * u4_to_f32_magic(nib_l) + bias_s);
                        sh_kv[sh_row + kv_d_hi + e_off] =
                            f16::cast_from(s * u4_to_f32_magic(nib_h) + bias_s);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for e in 0..8usize {
                    sh_kv[sh_row + kv_d_lo + e] = z;
                    sh_kv[sh_row + kv_d_hi + e] = z;
                }
            }
        }
        sync_cube();

        // 2. Scores S = (Q @ K^T) * scale -> sh_s[32 x 32].
        let c_s = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for d_sub in 0..8usize {
            let d_off = d_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_q.slice((qm * 16usize) * 136usize + d_off, 32usize * 136usize),
                136u32,
            );
            cmma::load(
                &mut b_mat,
                sh_kv.slice((kn * 16usize) * 136usize + d_off, 32usize * 136usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_s, &c_s);
        }
        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_s,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let sr = qm * 16usize + (idx / 16usize);
            let sc = kn * 16usize + (idx % 16usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale;
        }
        sync_cube();

        // 3. Causal online softmax per Q row (threads 0..32).
        if tid < 32usize {
            let r = tid;
            let gb = b_base + r;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let s_row = r * 32usize;
            let mut m_tile = f32::new(-1.0e30_f32);
            #[unroll]
            for j in 0..32usize {
                let kv_pos = t_base + j;
                let ok = row_valid && (kv_pos < max_kv) && (kv_pos <= pos_q);
                let val = select(ok, sh_s[s_row + j], f32::new(-1.0e30_f32));
                m_tile = f32::max(m_tile, val);
            }
            let m_old = sh_m[r];
            let m_new = f32::max(m_old, m_tile);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp(m_old - m_new), 0.0f32);
            sh_alpha[r] = alpha;

            let m_new_valid = m_new > -1.0e29_f32;
            let mut l_tile = 0.0f32;
            #[unroll]
            for j in 0..32usize {
                let kv_pos = t_base + j;
                let ok = row_valid && m_new_valid && (kv_pos < max_kv) && (kv_pos <= pos_q);
                let p_val = select(ok, f32::exp(sh_s[s_row + j] - m_new), 0.0f32);
                sh_p[s_row + j] = f16::cast_from(p_val);
                l_tile += p_val;
            }
            sh_m[r] = m_new;
            sh_l[r] = sh_l[r] * alpha + l_tile;
        }
        sync_cube();

        // 4. Rescale sh_o by alpha AND dequantize V transposed into sh_kv[d * 40 + tk].
        #[unroll]
        for e in 0..32usize {
            let idx = e * 128usize + tid;
            let qr = idx / 128usize;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }
        #[unroll]
        for pass in 0..2usize {
            let tk = pass * 16usize + kv_r_in;
            let kv_pos = t_base + tk;
            if kv_pos < max_kv {
                let blk_idx = kv_pos / bs;
                let slot = kv_pos % bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * rstride;
                let s = unpack_ue5m3(v_cache[row_base] >> kv_sc_shift);
                let bias_s = -8.0f32 * s;
                #[unroll]
                for wi in 0..2usize {
                    let word = v_cache[row_base + kv_w_base + wi];
                    #[unroll]
                    for bi in 0..4usize {
                        let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                        let nib_l = byte & 0x0Fu32;
                        let nib_h = byte >> 4u32;
                        let e_off = wi * 4usize + bi;
                        sh_kv[(kv_d_lo + e_off) * 40usize + tk] =
                            f16::cast_from(s * u4_to_f32_magic(nib_l) + bias_s);
                        sh_kv[(kv_d_hi + e_off) * 40usize + tk] =
                            f16::cast_from(s * u4_to_f32_magic(nib_h) + bias_s);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for e in 0..8usize {
                    sh_kv[(kv_d_lo + e) * 40usize + tk] = z;
                    sh_kv[(kv_d_hi + e) * 40usize + tk] = z;
                }
            }
        }
        sync_cube();

        // 5. Accumulate O += P[32 x 32] @ V[32 x 128].
        // p=0,1 handle qm=0 (rows 0..16), p=2,3 handle qm=1 (rows 16..32);
        // dn_grp=0 handles d=0..64, dn_grp=1 handles d=64..128 across 4 d_sub chunks of 16.
        #[unroll]
        for d_sub in 0..4usize {
            let d0 = dn_grp * 64usize + d_sub * 16usize;
            let c_o = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_p.slice((qm * 16usize) * 32usize + k_off, 32usize * 32usize),
                    32u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_kv.slice(d0 * 40usize + k_off, 128usize * 40usize),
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
                let ocol = d0 + (idx % 16usize);
                sh_o[orow * 128usize + ocol] += sh_tmp[tmp_base + idx];
            }
        }
        sync_cube();

        t_base += 32usize;
    }

    // 6. Normalize sh_o / sh_l and store out[(b_base + r) * nh * 128 + h * 128 + d].
    #[unroll]
    for e in 0..32usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        if gb < batch_u {
            let inv_l = 1.0f32 / sh_l[qr];
            out[(gb * nh + h) * 128usize + qd] = sh_o[idx] * inv_l;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
) {
    flash_attention_kv_q4h_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        None,
        None,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        scale,
        0,
        None,
    );
}

/// Extended `KV_Q4_H` FlashAttention dispatch supporting sliding window (`window_size`),
/// attention `sinks`, all `head_dim` multiples of 32 up to 512, WMMA prefill (`head_dim == 128`),
/// and zero-allocation Split-K Flash-Decoding when `partial_out` + `partial_ml` scratch buffers are supplied.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_q4h_ex(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    scale: f32,
    window_size: usize,
    sinks: Option<&GpuBuffer>,
) {
    if batch >= 16
        && head_dim == 128
        && window_size == 0
        && sinks.is_none()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
    {
        unsafe {
            flash_attention_kv_q4h_prefill_wmma_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(32) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                row_stride_u32 as u32,
                scale,
                batch as u32,
            );
        }
        dev.record_launch();
        return;
    }

    let cube_dim = dev.profile.plane_dim.max(32);
    let win_len = if window_size > 0 {
        (pos_start + 1).min(window_size)
    } else {
        pos_start + 1
    };
    if batch == 1
        && win_len >= 128
        && let (Some(p_out), Some(p_ml)) = (partial_out, partial_ml)
    {
        let out_per_split = n_heads * head_dim;
        let ml_per_split = n_heads * 2;
        if out_per_split > 0 && ml_per_split > 0 {
            let max_out_splits = p_out.len / out_per_split;
            let max_ml_splits = p_ml.len / ml_per_split;
            let n_splits = (win_len / 64)
                .min(16)
                .min(max_out_splits)
                .min(max_ml_splits);
            if n_splits >= 2 {
                let sink_buf = sinks.unwrap_or(q_rot);
                let has_sinks = sinks.is_some();
                if head_dim == 128 && cube_dim == 32 && n_heads.is_multiple_of(n_kv_heads) {
                    let gqa = n_heads / n_kv_heads;
                    let gqa_grp = if gqa.is_multiple_of(4) {
                        4usize
                    } else if gqa.is_multiple_of(2) {
                        2usize
                    } else {
                        1usize
                    };
                    unsafe {
                        flash_attention_kv_q4h_split_hd128_gqa_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(
                                batch as u32,
                                (n_heads / gqa_grp) as u32,
                                n_splits as u32,
                            ),
                            CubeDim::new_1d(cube_dim),
                            q_rot.as_arg(),
                            block_table.as_arg(),
                            k_cache.as_arg(),
                            v_cache.as_arg(),
                            sink_buf.as_arg(),
                            p_out.as_arg(),
                            p_ml.as_arg(),
                            pos_start as u32,
                            n_heads as u32,
                            n_kv_heads as u32,
                            block_size as u32,
                            row_stride_u32 as u32,
                            window_size as u32,
                            scale,
                            n_splits as u32,
                            gqa_grp,
                            has_sinks,
                        );
                        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                            &dev.client,
                            CubeCount::Static(batch as u32, n_heads as u32, 1),
                            CubeDim::new_1d(cube_dim),
                            p_out.as_arg(),
                            p_ml.as_arg(),
                            out_rot.as_arg(),
                            n_heads as u32,
                            head_dim as u32,
                            n_splits as u32,
                        );
                    }
                    dev.record_launch();
                    dev.record_launch();
                    return;
                }
                unsafe {
                    flash_attention_kv_q4h_split_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
                        CubeDim::new_1d(cube_dim),
                        q_rot.as_arg(),
                        block_table.as_arg(),
                        k_cache.as_arg(),
                        v_cache.as_arg(),
                        sink_buf.as_arg(),
                        p_out.as_arg(),
                        p_ml.as_arg(),
                        pos_start as u32,
                        n_heads as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        block_size as u32,
                        row_stride_u32 as u32,
                        window_size as u32,
                        scale,
                        n_splits as u32,
                        has_sinks,
                    );
                    flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(batch as u32, n_heads as u32, 1),
                        CubeDim::new_1d(cube_dim),
                        p_out.as_arg(),
                        p_ml.as_arg(),
                        out_rot.as_arg(),
                        n_heads as u32,
                        head_dim as u32,
                        n_splits as u32,
                    );
                }
                dev.record_launch();
                dev.record_launch();
                return;
            }
        }
    }

    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();
    unsafe {
        flash_attention_kv_q4h_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            sink_buf.as_arg(),
            out_rot.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            window_size as u32,
            scale,
            has_sinks,
        );
    }
    dev.record_launch();
}

/// Split-K sparse FlashAttention over `KV_Q4_H` using GPU-selected MSA block indices `[batch, n_kv_heads, k_sel]`.
/// Output remains in block-32 Hadamard space (`out_rot`) so `U_PROG24`/`U3_SLICED` `O_proj` consumes it with zero extra FWHT.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn sparse_flash_attention_kv_q4h_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;
    let scale_words = (hd / 32usize).div_ceil(4usize);

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let q_base = (b * nh + h) * hd;
    let d1 = tid + pdim;
    let d2 = tid + pdim * 2usize;
    let d3 = tid + pdim * 3usize;

    let q0 = if tid < hd {
        q_rot[q_base + tid]
    } else {
        0.0f32
    };
    let q1 = if d1 < hd { q_rot[q_base + d1] } else { 0.0f32 };
    let q2 = if d2 < hd { q_rot[q_base + d2] } else { 0.0f32 };
    let q3 = if d3 < hd { q_rot[q_base + d3] } else { 0.0f32 };

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let sel_base = (b * nkv + kv_h) * k_u;
    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            for t in t_start..t_end {
                let blk_idx = t / kv_bs;
                let slot = t % kv_bs;
                let phys_blk = block_table[blk_idx] as usize;
                let row_base = ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                let mut local_dot = 0.0f32;
                if tid < hd {
                    local_dot += q0 * read_kv_q4h_elem(k_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    local_dot += q1 * read_kv_q4h_elem(k_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    local_dot += q2 * read_kv_q4h_elem(k_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    local_dot += q3 * read_kv_q4h_elem(k_cache, row_base, scale_words, d3);
                }

                let score = plane_sum(local_dot) * scale;
                let m_new = f32::max(m_i, score);
                let alpha = f32::exp(m_i - m_new);
                let p = f32::exp(score - m_new);

                if tid < hd {
                    acc0 = acc0 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, tid);
                }
                if d1 < hd {
                    acc1 = acc1 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d1);
                }
                if d2 < hd {
                    acc2 = acc2 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d2);
                }
                if d3 < hd {
                    acc3 = acc3 * alpha + p * read_kv_q4h_elem(v_cache, row_base, scale_words, d3);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
    }

    let bh = b * nh + h;
    let out_base = (bh * splits_u + sp) * hd;
    if tid < hd {
        partial_out[out_base + tid] = acc0;
    }
    if d1 < hd {
        partial_out[out_base + d1] = acc1;
    }
    if d2 < hd {
        partial_out[out_base + d2] = acc2;
    }
    if d3 < hd {
        partial_out[out_base + d3] = acc3;
    }
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
}

/// LDS-shared GQA-16 split-K sparse FlashAttention over `KV_Q4_H` (`head_dim == 128`, Wave32, `gqa % 16 == 0`).
/// Four Wave32 planes cooperatively load each 4-token KV tile into 4 KiB LDS and reuse K+V across 16 Q heads
/// (`16x` less KV DRAM traffic than per-head sparse attention). Output stays in block-32 Hadamard space (`out_rot`).
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn sparse_flash_attention_kv_q4h_gqa16_split_kernel(
    q_rot: &[f32],
    sel_blocks: &[u32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    kv_block_size: u32,
    msa_block_size: u32,
    k_sel: u32,
    row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h_base = (CUBE_POS_Y as usize) * 16usize;
    let sp = CUBE_POS_Z as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h_base / (nh / nkv);
    let pos_q = (pos_start as usize) + b;
    let k_u = k_sel as usize;
    let msa_bs = msa_block_size as usize;
    let kv_bs = kv_block_size as usize;
    let splits_u = n_splits as usize;

    let chunk = k_u.div_ceil(splits_u);
    let sel_start = sp * chunk;
    let sel_end = (sel_start + chunk).min(k_u);

    let qh0 = h_base + p * 4usize;
    let qh1 = qh0 + 1usize;
    let qh2 = qh0 + 2usize;
    let qh3 = qh0 + 3usize;
    let qb0 = (b * nh + qh0) * 128usize + lane;
    let qb1 = (b * nh + qh1) * 128usize + lane;
    let qb2 = (b * nh + qh2) * 128usize + lane;
    let qb3 = (b * nh + qh3) * 128usize + lane;

    let q0_0 = q_rot[qb0];
    let q0_1 = q_rot[qb0 + 32usize];
    let q0_2 = q_rot[qb0 + 64usize];
    let q0_3 = q_rot[qb0 + 96usize];
    let q1_0 = q_rot[qb1];
    let q1_1 = q_rot[qb1 + 32usize];
    let q1_2 = q_rot[qb1 + 64usize];
    let q1_3 = q_rot[qb1 + 96usize];
    let q2_0 = q_rot[qb2];
    let q2_1 = q_rot[qb2 + 32usize];
    let q2_2 = q_rot[qb2 + 64usize];
    let q2_3 = q_rot[qb2 + 96usize];
    let q3_0 = q_rot[qb3];
    let q3_1 = q_rot[qb3 + 32usize];
    let q3_2 = q_rot[qb3 + 64usize];
    let q3_3 = q_rot[qb3 + 96usize];

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = 0.0f32;

    let mut a0_0 = 0.0f32;
    let mut a0_1 = 0.0f32;
    let mut a0_2 = 0.0f32;
    let mut a0_3 = 0.0f32;
    let mut a1_0 = 0.0f32;
    let mut a1_1 = 0.0f32;
    let mut a1_2 = 0.0f32;
    let mut a1_3 = 0.0f32;
    let mut a2_0 = 0.0f32;
    let mut a2_1 = 0.0f32;
    let mut a2_2 = 0.0f32;
    let mut a2_3 = 0.0f32;
    let mut a3_0 = 0.0f32;
    let mut a3_1 = 0.0f32;
    let mut a3_2 = 0.0f32;
    let mut a3_3 = 0.0f32;

    let mut sh_k = Shared::<[f32]>::new_slice(512usize);
    let mut sh_v = Shared::<[f32]>::new_slice(512usize);

    let byte_idx = lane % 16usize;
    let w_off = 1usize + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = lane < 16usize;
    let sel_base = (b * nkv + kv_h) * k_u;

    for s_idx in sel_start..sel_end {
        let mb = sel_blocks[sel_base + s_idx] as usize;
        if mb != 0xFFFF_FFFFusize {
            let t_start = mb * msa_bs;
            let t_end = (t_start + msa_bs).min(pos_q + 1usize);
            let mut t_base = t_start;
            while t_base < t_end {
                let t_load = t_base + p;
                if t_load < t_end {
                    let blk_idx = t_load / kv_bs;
                    let slot = t_load % kv_bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base =
                        ((phys_blk * kv_bs + slot) * nkv + kv_h) * (row_stride_u32 as usize);

                    let ksw = k_cache[row_base];
                    let ks0 = unpack_ue5m3(ksw);
                    let ks1 = unpack_ue5m3(ksw >> 8u32);
                    let ks2 = unpack_ue5m3(ksw >> 16u32);
                    let ks3 = unpack_ue5m3(ksw >> 24u32);

                    let kb0 = (k_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let kb1 = (k_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let kb2 = (k_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let kb3 = (k_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    let sh_off = p * 128usize + lane;
                    sh_k[sh_off] =
                        ks0 * (u4_to_f32_magic(select(is_lo, kb0 & 0xFu32, kb0 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 32usize] =
                        ks1 * (u4_to_f32_magic(select(is_lo, kb1 & 0xFu32, kb1 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 64usize] =
                        ks2 * (u4_to_f32_magic(select(is_lo, kb2 & 0xFu32, kb2 >> 4u32)) - 8.0f32);
                    sh_k[sh_off + 96usize] =
                        ks3 * (u4_to_f32_magic(select(is_lo, kb3 & 0xFu32, kb3 >> 4u32)) - 8.0f32);

                    let vsw = v_cache[row_base];
                    let vs0 = unpack_ue5m3(vsw);
                    let vs1 = unpack_ue5m3(vsw >> 8u32);
                    let vs2 = unpack_ue5m3(vsw >> 16u32);
                    let vs3 = unpack_ue5m3(vsw >> 24u32);

                    let vb0 = (v_cache[row_base + w_off] >> byte_sh) & 0xFFu32;
                    let vb1 = (v_cache[row_base + w_off + 4usize] >> byte_sh) & 0xFFu32;
                    let vb2 = (v_cache[row_base + w_off + 8usize] >> byte_sh) & 0xFFu32;
                    let vb3 = (v_cache[row_base + w_off + 12usize] >> byte_sh) & 0xFFu32;

                    sh_v[sh_off] =
                        vs0 * (u4_to_f32_magic(select(is_lo, vb0 & 0xFu32, vb0 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 32usize] =
                        vs1 * (u4_to_f32_magic(select(is_lo, vb1 & 0xFu32, vb1 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 64usize] =
                        vs2 * (u4_to_f32_magic(select(is_lo, vb2 & 0xFu32, vb2 >> 4u32)) - 8.0f32);
                    sh_v[sh_off + 96usize] =
                        vs3 * (u4_to_f32_magic(select(is_lo, vb3 & 0xFu32, vb3 >> 4u32)) - 8.0f32);
                }
                sync_cube();

                let u_end = (t_end - t_base).min(4usize);
                for u in 0..u_end {
                    let u_off = u * 128usize + lane;
                    let kf0 = sh_k[u_off];
                    let kf1 = sh_k[u_off + 32usize];
                    let kf2 = sh_k[u_off + 64usize];
                    let kf3 = sh_k[u_off + 96usize];

                    let sc0 = plane_sum(fma(q0_0, kf0, fma(q0_1, kf1, fma(q0_2, kf2, q0_3 * kf3))))
                        * scale;
                    let sc1 = plane_sum(fma(q1_0, kf0, fma(q1_1, kf1, fma(q1_2, kf2, q1_3 * kf3))))
                        * scale;
                    let sc2 = plane_sum(fma(q2_0, kf0, fma(q2_1, kf1, fma(q2_2, kf2, q2_3 * kf3))))
                        * scale;
                    let sc3 = plane_sum(fma(q3_0, kf0, fma(q3_1, kf1, fma(q3_2, kf2, q3_3 * kf3))))
                        * scale;

                    let m0n = f32::max(m0, sc0);
                    let al0 = f32::exp(m0 - m0n);
                    let p0 = f32::exp(sc0 - m0n);

                    let m1n = f32::max(m1, sc1);
                    let al1 = f32::exp(m1 - m1n);
                    let p1 = f32::exp(sc1 - m1n);

                    let m2n = f32::max(m2, sc2);
                    let al2 = f32::exp(m2 - m2n);
                    let p2 = f32::exp(sc2 - m2n);

                    let m3n = f32::max(m3, sc3);
                    let al3 = f32::exp(m3 - m3n);
                    let p3 = f32::exp(sc3 - m3n);

                    let vf0 = sh_v[u_off];
                    let vf1 = sh_v[u_off + 32usize];
                    let vf2 = sh_v[u_off + 64usize];
                    let vf3 = sh_v[u_off + 96usize];

                    a0_0 = fma(p0, vf0, a0_0 * al0);
                    a0_1 = fma(p0, vf1, a0_1 * al0);
                    a0_2 = fma(p0, vf2, a0_2 * al0);
                    a0_3 = fma(p0, vf3, a0_3 * al0);
                    l0 = l0 * al0 + p0;
                    m0 = m0n;

                    a1_0 = fma(p1, vf0, a1_0 * al1);
                    a1_1 = fma(p1, vf1, a1_1 * al1);
                    a1_2 = fma(p1, vf2, a1_2 * al1);
                    a1_3 = fma(p1, vf3, a1_3 * al1);
                    l1 = l1 * al1 + p1;
                    m1 = m1n;

                    a2_0 = fma(p2, vf0, a2_0 * al2);
                    a2_1 = fma(p2, vf1, a2_1 * al2);
                    a2_2 = fma(p2, vf2, a2_2 * al2);
                    a2_3 = fma(p2, vf3, a2_3 * al2);
                    l2 = l2 * al2 + p2;
                    m2 = m2n;

                    a3_0 = fma(p3, vf0, a3_0 * al3);
                    a3_1 = fma(p3, vf1, a3_1 * al3);
                    a3_2 = fma(p3, vf2, a3_2 * al3);
                    a3_3 = fma(p3, vf3, a3_3 * al3);
                    l3 = l3 * al3 + p3;
                    m3 = m3n;
                }
                sync_cube();
                t_base += 4usize;
            }
        }
    }

    let ob0 = ((b * nh + qh0) * splits_u + sp) * 128usize + lane;
    partial_out[ob0] = a0_0;
    partial_out[ob0 + 32usize] = a0_1;
    partial_out[ob0 + 64usize] = a0_2;
    partial_out[ob0 + 96usize] = a0_3;

    let ob1 = ((b * nh + qh1) * splits_u + sp) * 128usize + lane;
    partial_out[ob1] = a1_0;
    partial_out[ob1 + 32usize] = a1_1;
    partial_out[ob1 + 64usize] = a1_2;
    partial_out[ob1 + 96usize] = a1_3;

    let ob2 = ((b * nh + qh2) * splits_u + sp) * 128usize + lane;
    partial_out[ob2] = a2_0;
    partial_out[ob2 + 32usize] = a2_1;
    partial_out[ob2 + 64usize] = a2_2;
    partial_out[ob2 + 96usize] = a2_3;

    let ob3 = ((b * nh + qh3) * splits_u + sp) * 128usize + lane;
    partial_out[ob3] = a3_0;
    partial_out[ob3 + 32usize] = a3_1;
    partial_out[ob3 + 64usize] = a3_2;
    partial_out[ob3 + 96usize] = a3_3;

    if lane == 0usize {
        let ml0 = ((b * nh + qh0) * splits_u + sp) * 2usize;
        partial_ml[ml0] = m0;
        partial_ml[ml0 + 1usize] = l0;
        let ml1 = ((b * nh + qh1) * splits_u + sp) * 2usize;
        partial_ml[ml1] = m1;
        partial_ml[ml1 + 1usize] = l1;
        let ml2 = ((b * nh + qh2) * splits_u + sp) * 2usize;
        partial_ml[ml2] = m2;
        partial_ml[ml2 + 1usize] = l2;
        let ml3 = ((b * nh + qh3) * splits_u + sp) * 2usize;
        partial_ml[ml3] = m3;
        partial_ml[ml3 + 1usize] = l3;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_kv_q4h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    sel_blocks: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_block_size: usize,
    msa_block_size: usize,
    k_sel: usize,
    row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    if head_dim == 128
        && cube_dim == 32
        && n_heads.is_multiple_of(n_kv_heads)
        && (n_heads / n_kv_heads).is_multiple_of(16)
    {
        unsafe {
            sparse_flash_attention_kv_q4h_gqa16_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / 16) as u32, n_splits as u32),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                sel_blocks.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                kv_block_size as u32,
                msa_block_size as u32,
                k_sel as u32,
                row_stride_u32 as u32,
                scale,
                n_splits as u32,
            );
            flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(cube_dim),
                partial_out.as_arg(),
                partial_ml.as_arg(),
                out_rot.as_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        sparse_flash_attention_kv_q4h_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            sel_blocks.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            kv_block_size as u32,
            msa_block_size as u32,
            k_sel as u32,
            row_stride_u32 as u32,
            scale,
            n_splits as u32,
        );
        flash_attention_kv_q4h_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

// ============================================================================
// 9. Asymmetric Split-K Flash-Decoding: K4V3H & K4V2H (Zero SMEM LUT, Zero QJL)
// ============================================================================

#[cube]
pub(super) fn read_kv_q3h_elem(
    cache: &[u32],
    row_base: usize,
    scale_words: usize,
    d: usize,
) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 3usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 2u32)
        | (((cache[p_base + 1usize] >> idx) & 1u32) << 1u32)
        | ((cache[p_base + 2usize] >> idx) & 1u32);
    kv_q3_centroid_reg(c) * scale
}

#[cube]
pub(super) fn read_kv_q2h_elem(
    cache: &[u32],
    row_base: usize,
    scale_words: usize,
    d: usize,
) -> f32 {
    let b = d / 32usize;
    let g = b / 4usize;
    let s_word = cache[row_base + g / 4usize];
    let s_byte = (s_word >> (((g % 4usize) * 8usize) as u32)) & 0xFFu32;
    let scale = unpack_ue5m3(s_byte);
    let idx = (d % 32usize) as u32;
    let p_base = row_base + scale_words + b * 2usize;
    let c = (((cache[p_base] >> idx) & 1u32) << 1u32) | ((cache[p_base + 1usize] >> idx) & 1u32);
    kv_q2_centroid_reg(c) * scale
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn flash_attention_kv_asym_split_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    partial_out: &mut [f32],
    partial_ml: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    scale: f32,
    n_splits: u32,
    win_size: u32,
    #[comptime] v_bits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let sp = CUBE_POS_Z as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let kv_len = (pos_start as usize) + b + 1usize;
    let splits_u = n_splits as usize;
    let win_u = win_size as usize;

    let win_start = if win_u > 0usize && kv_len > win_u {
        kv_len - win_u
    } else {
        0usize
    };
    let span = kv_len - win_start;
    let chunk = span.div_ceil(splits_u);
    let sp_start = win_start + sp * chunk;
    let sp_end = usize::min(win_start + (sp + 1usize) * chunk, kv_len);

    let k_scale_words = (hd / 32usize).div_ceil(4usize);
    let v_scale_words = hd.div_ceil(128usize).div_ceil(4usize);

    let q_base = (b * nh + h) * hd;
    let mut sh_q = Shared::<[f32]>::new_slice(512usize);
    let mut sh_acc = Shared::<[f32]>::new_slice(512usize);
    let mut d = tid;
    while d < hd {
        sh_q[d] = q_rot[q_base + d];
        sh_acc[d] = 0.0f32;
        d += pdim;
    }

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = f32::new(0.0f32);

    for t in sp_start..sp_end {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * (block_size as usize) + slot) * nkv + kv_h;
        let k_row_base = slot_head * (k_row_stride_u32 as usize);
        let v_row_base = slot_head * (v_row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut dk = tid;
        while dk < hd {
            local_dot += sh_q[dk] * read_kv_q4h_elem(k_cache, k_row_base, k_scale_words, dk);
            dk += pdim;
        }

        let score = plane_sum(local_dot) * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        let mut dv = tid;
        while dv < hd {
            let v_val = if comptime!(v_bits == 2u32) {
                read_kv_q2h_elem(v_cache, v_row_base, v_scale_words, dv)
            } else {
                read_kv_q3h_elem(v_cache, v_row_base, v_scale_words, dv)
            };
            sh_acc[dv] = sh_acc[dv] * alpha + p * v_val;
            dv += pdim;
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    let bh = b * nh + h;
    if tid == 0usize {
        let ml_base = (bh * splits_u + sp) * 2usize;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1usize] = l_i;
    }
    let p_base = (bh * splits_u + sp) * hd;
    let mut dw = tid;
    while dw < hd {
        partial_out[p_base + dw] = sh_acc[dw];
        dw += pdim;
    }
}

#[cube(launch_unchecked)]
pub(super) fn flash_attention_kv_asym_reduce_kernel(
    partial_out: &[f32],
    partial_ml: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd = head_dim as usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30_f32);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let m_sp = partial_ml[ml_base];
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp(m_sp - m_max) * l_sp;
        }
    }

    let o_base = bh * hd;
    let inv_l = 1.0f32 / sum_l;
    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let m_sp = partial_ml[ml_base];
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = f32::exp(m_sp - m_max);
                let p_base = (bh * splits_u + sp) * hd;
                acc += w * partial_out[p_base + d];
            }
        }
        out[o_base + d] = acc * inv_l;
        d += pdim;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_flash_attention_asym_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
    window_size: usize,
    v_bits: u32,
) {
    let cube_dim = dev.profile.plane_dim.max(32);
    unsafe {
        flash_attention_kv_asym_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, n_splits as u32),
            CubeDim::new_1d(cube_dim),
            q_rot.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            v_cache.as_arg(),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            pos_start as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            k_row_stride_u32 as u32,
            v_row_stride_u32 as u32,
            scale,
            n_splits as u32,
            window_size as u32,
            v_bits,
        );
        flash_attention_kv_asym_reduce_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            partial_out.as_arg(),
            partial_ml.as_arg(),
            out_rot.as_arg(),
            n_heads as u32,
            head_dim as u32,
            n_splits as u32,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q3_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v3h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        0,
        3,
    );
}

/// Asymmetric FlashAttention dispatch (`K = KV_Q4_H`, `V = KV_Q3_H`) for decode (`n_splits`), SWA (`window_size`), and prefill (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v3h_ex(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    window_size: usize,
) {
    launch_flash_attention_asym_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        partial_out,
        partial_ml,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        window_size,
        3,
    );
}

/// Asymmetric FlashAttention dispatch (`K = KV_Q4_H`, `V = KV_Q2_H`) for decode (`n_splits`), SWA (`window_size`), and prefill (`batch >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v2h_ex(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    window_size: usize,
) {
    launch_flash_attention_asym_ex(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        out_rot,
        partial_out,
        partial_ml,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        window_size,
        2,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_flash_attention_asym_ex(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    out_rot: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    window_size: usize,
    v_bits: u32,
) {
    let win_len = if window_size > 0 {
        (pos_start + batch).min(window_size)
    } else {
        pos_start + batch
    };
    let want_splits = if batch == 1 && win_len >= 128 {
        (win_len / 64).clamp(1, 16)
    } else {
        1
    };
    let out_per_split = batch * n_heads * head_dim;
    let ml_per_split = batch * n_heads * 2;
    if let (Some(po), Some(pm)) = (partial_out, partial_ml)
        && out_per_split > 0
        && ml_per_split > 0
    {
        let max_s = (po.len / out_per_split).min(pm.len / ml_per_split);
        if max_s >= 1 {
            let n_splits = want_splits.min(max_s).max(1);
            launch_flash_attention_asym_split(
                dev,
                q_rot,
                block_table,
                k_cache,
                v_cache,
                po,
                pm,
                out_rot,
                batch,
                pos_start,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                k_row_stride_u32,
                v_row_stride_u32,
                scale,
                n_splits,
                window_size,
                v_bits,
            );
            return;
        }
    }
    let po_tmp = dev.empty_f32(out_per_split.max(1));
    let pm_tmp = dev.empty_f32(ml_per_split.max(1));
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        &po_tmp,
        &pm_tmp,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        1,
        window_size,
        v_bits,
    );
}

/// Asymmetric Split-K Flash-Decoding (`K = KV_Q4_H`, `V = KV_Q2_H`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_kv_k4v2h_split(
    dev: &UmaDevice,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: &GpuBuffer,
    partial_ml: &GpuBuffer,
    out_rot: &GpuBuffer,
    batch: usize,
    pos_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    n_splits: usize,
) {
    launch_flash_attention_asym_split(
        dev,
        q_rot,
        block_table,
        k_cache,
        v_cache,
        partial_out,
        partial_ml,
        out_rot,
        batch,
        pos_start,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        k_row_stride_u32,
        v_row_stride_u32,
        scale,
        n_splits,
        0,
        2,
    );
}
