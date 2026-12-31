//! Apple Silicon (`metal-native`) register-only GQA-grouped Wave32 Split-K Flash-Decoding
//! and `cmma8` (`8x8x8`, `<= 32 KiB` threadgroup memory) tiled prefill attention kernels for
//! Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, and `K4V2`).

use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::quant::unpack_ue5m3;

const LOG2_E: f32 = core::f32::consts::LOG2_E;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd128_kernel`] (`26,048 B = 25.44 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES: usize =
    (16 * 136 + 128 * 36 + 16 * 32) * 2 + (16 * 128 + 16 * 32 + 4 * 64 + 16 * 3) * 4;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel`] for `head_dim == 256`
/// (`22,240 B = 21.72 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES: usize =
    (8 * 136 + 128 * 36 + 8 * 32) * 2 + (8 * 256 + 8 * 32 + 4 * 64 + 8 * 3) * 4;

/// Exact threadgroup (shared) memory footprint in bytes of
/// [`flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel`] for `head_dim == 512`
/// (`30,432 B = 29.72 KiB <= 32 KiB`).
pub const METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES: usize =
    (8 * 136 + 128 * 36 + 8 * 32) * 2 + (8 * 512 + 8 * 32 + 4 * 64 + 8 * 3) * 4;

#[cube]
#[inline]
fn u4_to_signed_f32_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | nib) - 8388616.0f32
}

#[cube]
#[inline]
fn metal_kv_q3_centroid(code: u32) -> f32 {
    let sign_pos = (code & 4u32) != 0u32;
    let mag_idx = select(sign_pos, code & 3u32, 3u32 - (code & 3u32));
    let m01 = select(mag_idx == 0u32, 0.2451f32, 0.7560f32);
    let m23 = select(mag_idx == 2u32, 1.3440f32, 2.1519f32);
    let mag = select(mag_idx < 2u32, m01, m23);
    select(sign_pos, mag, -mag)
}

#[cube]
#[inline]
fn metal_kv_q2_centroid(code: u32) -> f32 {
    let sign_pos = (code & 2u32) != 0u32;
    let is_outer = (code == 0u32) || (code == 3u32);
    let mag = select(is_outer, 1.5104f32, 0.4528f32);
    select(sign_pos, mag, -mag)
}

#[cfg(test)]
pub(crate) static TEST_BYPASS_KV_ATTN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) static TEST_KV_GQA_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn kv_attn_override() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| {
        std::env::var("DUBU_METAL_KV_ATTN")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    })
    .as_deref()
}

#[inline]
fn kv_attn_enabled() -> bool {
    #[cfg(test)]
    if TEST_BYPASS_KV_ATTN.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    !matches!(kv_attn_override(), Some("0") | Some("off"))
}

/// Choose the optimal GQA query-head grouping for register-only Wave32 rotated KV attention.
#[inline]
pub fn select_metal_kv_gqa_group(_head_dim: usize, gqa: usize) -> usize {
    #[cfg(test)]
    let max_grp = {
        let ov = TEST_KV_GQA_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if matches!(ov, 1 | 2 | 4) {
            ov
        } else {
            match kv_attn_override() {
                Some("gqa1") => 1usize,
                Some("gqa2") => 2usize,
                Some("gqa4") => 4usize,
                _ => 4usize,
            }
        }
    };
    #[cfg(not(test))]
    let max_grp = match kv_attn_override() {
        Some("gqa1") => 1usize,
        Some("gqa2") => 2usize,
        Some("gqa4") => 4usize,
        // Guarded uniform rescaling eliminates live `al0..al3` registers across the V loop,
        // allowing `gqa_grp = 4` across `hd = 128, 256, 512` (cutting KV DRAM reads 4x;
        // live Apple M4 A/B confirms 4.41x-4.85x on Gemma 4 31B global hd=512 gqa=8 layers).
        _ => 4usize,
    };
    if max_grp >= 4 && gqa.is_multiple_of(4) {
        4
    } else if max_grp >= 2 && gqa.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Register-only (`0 B` threadgroup memory), GQA-grouped Wave32 Split-K / direct Flash-Decoding
/// kernel for Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, `K4V2`) covering
/// `head_dim in {128, 256, 512}` (`n_blk in {4, 8, 16}`).
///
/// Key Apple Silicon optimizations:
/// - **Packed splits (`pack_splits in {1, 2, 4}`)**: packs up to 4 Wave32 splits per threadgroup
///   (`CubeDim(128)`) for maximum simdgroup occupancy without `sync_cube()` barriers.
/// - **Block-hoisted paged loop**: loads `block_table[blk_idx]` once per `block_size` tokens and
///   advances `k_base`/`v_base` linearly (eliminating per-token division, modulo, and pointer chase).
/// - **Pre-scaled `log2` domain + uniform guarded rescaling**: pre-scales `Q` by `scale * LOG2_E`,
///   uses single-cycle `f32::exp2`, and skips `exp2` + `acc *= alpha` on ~99% of tokens (`sc <= m`).
/// - **Native 1-cycle `f32::cast_from` nibble dequant** + single-load-per-block K/V sharing across
///   `gqa_grp` (`1`, `2`, or `4`) query heads.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::implicit_saturating_sub,
    clippy::collapsible_if
)]
pub(crate) fn flash_attention_kv_rot_metal_gqa_kernel(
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
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    n_splits: u32,
    #[comptime] n_blk: usize,
    #[comptime] gqa_grp: usize,
    #[comptime] v_bits: u32,
    #[comptime] has_sinks: bool,
    #[comptime] direct_out: bool,
    #[comptime] pack_splits: usize,
) {
    let b = CUBE_POS_X as usize;
    let h0 = (CUBE_POS_Y as usize) * gqa_grp;
    let sp = if comptime!(pack_splits > 1usize) {
        (CUBE_POS_Z as usize) * pack_splits + (PLANE_POS as usize)
    } else {
        CUBE_POS_Z as usize
    };
    let tid = if comptime!(pack_splits > 1usize) {
        UNIT_POS_PLANE as usize
    } else {
        UNIT_POS_X as usize
    };
    let tid_u32 = tid as u32;

    let hd = comptime!(n_blk * 32usize);
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h0 / (nh / nkv);
    let bs = block_size as usize;
    let k_stride = k_row_stride_u32 as usize;
    let v_stride = v_row_stride_u32 as usize;
    let k_step = nkv * k_stride;
    let v_step = nkv * v_stride;
    let scale_log2 = scale * LOG2_E;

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
    let t_start = (t_min + sp * chunk).min(kv_len);
    let t_end = (t_start + chunk).min(kv_len);

    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let qb0 = (b * nh + h0) * hd + tid;
    let qb1 = (b * nh + h1) * hd + tid;
    let qb2 = (b * nh + h2) * hd + tid;
    let qb3 = (b * nh + h3) * hd + tid;

    let mut q0 = Array::<f32>::new(comptime!(n_blk));
    let mut a0 = Array::<f32>::new(comptime!(n_blk));
    let mut q1 = Array::<f32>::new(comptime!(if gqa_grp >= 2usize { n_blk } else { 1usize }));
    let mut a1 = Array::<f32>::new(comptime!(if gqa_grp >= 2usize { n_blk } else { 1usize }));
    let mut q2 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut a2 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut q3 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));
    let mut a3 = Array::<f32>::new(comptime!(if gqa_grp >= 4usize { n_blk } else { 1usize }));

    #[unroll]
    for blk in 0..comptime!(n_blk) {
        let off = blk * 32usize;
        q0[blk] = q_rot[qb0 + off] * scale_log2;
        a0[blk] = 0.0f32;
        if comptime!(gqa_grp >= 2usize) {
            q1[blk] = q_rot[qb1 + off] * scale_log2;
            a1[blk] = 0.0f32;
        }
        if comptime!(gqa_grp >= 4usize) {
            q2[blk] = q_rot[qb2 + off] * scale_log2;
            a2[blk] = 0.0f32;
            q3[blk] = q_rot[qb3 + off] * scale_log2;
            a3[blk] = 0.0f32;
        }
    }

    let mut m0 = f32::new(-1.0e30);
    let mut l0 = 0.0f32;
    let mut m1 = f32::new(-1.0e30);
    let mut l1 = 0.0f32;
    let mut m2 = f32::new(-1.0e30);
    let mut l2 = 0.0f32;
    let mut m3 = f32::new(-1.0e30);
    let mut l3 = 0.0f32;
    if comptime!(has_sinks) {
        if sp == 0usize {
            m0 = sinks[h0] * LOG2_E;
            l0 = 1.0f32;
            if comptime!(gqa_grp >= 2usize) {
                m1 = sinks[h1] * LOG2_E;
                l1 = 1.0f32;
            }
            if comptime!(gqa_grp >= 4usize) {
                m2 = sinks[h2] * LOG2_E;
                l2 = 1.0f32;
                m3 = sinks[h3] * LOG2_E;
                l3 = 1.0f32;
            }
        }
    }

    // K is always KV_Q4_H: `n_blk / 4` scale words followed by `4 * n_blk` packed nibble words.
    let k_scale_words = comptime!(n_blk / 4usize);
    let byte_idx = tid % 16usize;
    let k_w_off = k_scale_words + (byte_idx / 4usize);
    let byte_sh = ((byte_idx % 4usize) * 8usize) as u32;
    let is_lo = tid < 16usize;
    let v_scale_words = comptime!((n_blk / 4usize).div_ceil(4usize));

    let mut cur_t = t_start;
    while cur_t < t_end {
        let blk_idx = cur_t / bs;
        let slot_start = cur_t % bs;
        let n_slots = usize::min(bs - slot_start, t_end - cur_t);
        let phys_blk = block_table[blk_idx] as usize;
        let slot_head = (phys_blk * bs + slot_start) * nkv + kv_h;
        let mut k_base = slot_head * k_stride;
        let mut v_base = slot_head * v_stride;

        for _s in 0..n_slots {
            let mut dot0 = 0.0f32;
            let mut dot1 = 0.0f32;
            let mut dot2 = 0.0f32;
            let mut dot3 = 0.0f32;

            #[unroll]
            for sg in 0..comptime!(k_scale_words) {
                let ksw = k_cache[k_base + sg];
                #[unroll]
                for sub in 0..4usize {
                    let blk = sg * 4usize + sub;
                    let ks = unpack_ue5m3(ksw >> ((sub * 8usize) as u32));
                    let kb = (k_cache[k_base + k_w_off + blk * 4usize] >> byte_sh) & 0xFFu32;
                    let knib = select(is_lo, kb & 0xFu32, kb >> 4u32);
                    let kf = ks * u4_to_signed_f32_magic(knib);
                    dot0 = fma(q0[blk], kf, dot0);
                    if comptime!(gqa_grp >= 2usize) {
                        dot1 = fma(q1[blk], kf, dot1);
                    }
                    if comptime!(gqa_grp >= 4usize) {
                        dot2 = fma(q2[blk], kf, dot2);
                        dot3 = fma(q3[blk], kf, dot3);
                    }
                }
            }

            // Uniform guarded log2 softmax update (zero branch divergence across the simdgroup).
            let sc0 = plane_sum(dot0);
            let p0 = if sc0 > m0 {
                if l0 > 0.0f32 {
                    let al0 = f32::exp2(m0 - sc0);
                    l0 = fma(l0, al0, 1.0f32);
                    #[unroll]
                    for blk in 0..comptime!(n_blk) {
                        a0[blk] = a0[blk] * al0;
                    }
                } else {
                    l0 = 1.0f32;
                }
                m0 = sc0;
                1.0f32
            } else {
                let p = f32::exp2(sc0 - m0);
                l0 += p;
                p
            };

            let mut p1 = 0.0f32;
            if comptime!(gqa_grp >= 2usize) {
                let sc1 = plane_sum(dot1);
                p1 = if sc1 > m1 {
                    if l1 > 0.0f32 {
                        let al1 = f32::exp2(m1 - sc1);
                        l1 = fma(l1, al1, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a1[blk] = a1[blk] * al1;
                        }
                    } else {
                        l1 = 1.0f32;
                    }
                    m1 = sc1;
                    1.0f32
                } else {
                    let p = f32::exp2(sc1 - m1);
                    l1 += p;
                    p
                };
            }

            let mut p2 = 0.0f32;
            let mut p3 = 0.0f32;
            if comptime!(gqa_grp >= 4usize) {
                let sc2 = plane_sum(dot2);
                p2 = if sc2 > m2 {
                    if l2 > 0.0f32 {
                        let al2 = f32::exp2(m2 - sc2);
                        l2 = fma(l2, al2, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a2[blk] = a2[blk] * al2;
                        }
                    } else {
                        l2 = 1.0f32;
                    }
                    m2 = sc2;
                    1.0f32
                } else {
                    let p = f32::exp2(sc2 - m2);
                    l2 += p;
                    p
                };

                let sc3 = plane_sum(dot3);
                p3 = if sc3 > m3 {
                    if l3 > 0.0f32 {
                        let al3 = f32::exp2(m3 - sc3);
                        l3 = fma(l3, al3, 1.0f32);
                        #[unroll]
                        for blk in 0..comptime!(n_blk) {
                            a3[blk] = a3[blk] * al3;
                        }
                    } else {
                        l3 = 1.0f32;
                    }
                    m3 = sc3;
                    1.0f32
                } else {
                    let p = f32::exp2(sc3 - m3);
                    l3 += p;
                    p
                };
            }

            if comptime!(v_bits == 4u32) {
                #[unroll]
                for sg in 0..comptime!(k_scale_words) {
                    let vsw = v_cache[v_base + sg];
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = sg * 4usize + sub;
                        let vs = unpack_ue5m3(vsw >> ((sub * 8usize) as u32));
                        let vb = (v_cache[v_base + k_w_off + blk * 4usize] >> byte_sh) & 0xFFu32;
                        let vnib = select(is_lo, vb & 0xFu32, vb >> 4u32);
                        let vf = vs * u4_to_signed_f32_magic(vnib);
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            } else if comptime!(v_bits == 3u32) {
                let vsw = v_cache[v_base];
                #[unroll]
                for grp in 0..comptime!(n_blk / 4usize) {
                    let vs = unpack_ue5m3(vsw >> ((grp * 8usize) as u32));
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = grp * 4usize + sub;
                        let pb = v_base + v_scale_words + blk * 3usize;
                        let w2 = v_cache[pb];
                        let w1 = v_cache[pb + 1usize];
                        let w0 = v_cache[pb + 2usize];
                        let code = (((w2 >> tid_u32) & 1u32) << 2u32)
                            | (((w1 >> tid_u32) & 1u32) << 1u32)
                            | ((w0 >> tid_u32) & 1u32);
                        let vf = metal_kv_q3_centroid(code) * vs;
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            } else {
                let vsw = v_cache[v_base];
                #[unroll]
                for grp in 0..comptime!(n_blk / 4usize) {
                    let vs = unpack_ue5m3(vsw >> ((grp * 8usize) as u32));
                    #[unroll]
                    for sub in 0..4usize {
                        let blk = grp * 4usize + sub;
                        let pb = v_base + v_scale_words + blk * 2usize;
                        let w1 = v_cache[pb];
                        let w0 = v_cache[pb + 1usize];
                        let code = (((w1 >> tid_u32) & 1u32) << 1u32) | ((w0 >> tid_u32) & 1u32);
                        let vf = metal_kv_q2_centroid(code) * vs;
                        a0[blk] = fma(p0, vf, a0[blk]);
                        if comptime!(gqa_grp >= 2usize) {
                            a1[blk] = fma(p1, vf, a1[blk]);
                        }
                        if comptime!(gqa_grp >= 4usize) {
                            a2[blk] = fma(p2, vf, a2[blk]);
                            a3[blk] = fma(p3, vf, a3[blk]);
                        }
                    }
                }
            }

            k_base += k_step;
            v_base += v_step;
        }
        cur_t += n_slots;
    }

    if comptime!(direct_out) {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        #[unroll]
        for blk in 0..comptime!(n_blk) {
            partial_out[qb0 + blk * 32usize] = a0[blk] * inv_l0;
        }
        if comptime!(gqa_grp >= 2usize) {
            let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                partial_out[qb1 + blk * 32usize] = a1[blk] * inv_l1;
            }
        }
        if comptime!(gqa_grp >= 4usize) {
            let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
            let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                let off = blk * 32usize;
                partial_out[qb2 + off] = a2[blk] * inv_l2;
                partial_out[qb3 + off] = a3[blk] * inv_l3;
            }
        }
    } else {
        let out_b0 = ((b * nh + h0) * splits_u + sp) * hd + tid;
        #[unroll]
        for blk in 0..comptime!(n_blk) {
            partial_out[out_b0 + blk * 32usize] = a0[blk];
        }
        if tid == 0usize {
            let ml0 = ((b * nh + h0) * splits_u + sp) * 2usize;
            partial_ml[ml0] = m0;
            partial_ml[ml0 + 1usize] = l0;
        }
        if comptime!(gqa_grp >= 2usize) {
            let out_b1 = ((b * nh + h1) * splits_u + sp) * hd + tid;
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                partial_out[out_b1 + blk * 32usize] = a1[blk];
            }
            if tid == 0usize {
                let ml1 = ((b * nh + h1) * splits_u + sp) * 2usize;
                partial_ml[ml1] = m1;
                partial_ml[ml1 + 1usize] = l1;
            }
        }
        if comptime!(gqa_grp >= 4usize) {
            let out_b2 = ((b * nh + h2) * splits_u + sp) * hd + tid;
            let out_b3 = ((b * nh + h3) * splits_u + sp) * hd + tid;
            #[unroll]
            for blk in 0..comptime!(n_blk) {
                let off = blk * 32usize;
                partial_out[out_b2 + off] = a2[blk];
                partial_out[out_b3 + off] = a3[blk];
            }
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
}

/// Vectorized `float4` Split-K reduction in `log2` domain (`f32::exp2`, `head_dim % 4 == 0`).
#[cube(launch_unchecked)]
pub(crate) fn flash_attention_kv_rot_reduce_metal_kernel(
    partial_out: &[Vector<f32, Const<4>>],
    partial_ml: &[f32],
    out: &mut [Vector<f32, Const<4>>],
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let pdim = CUBE_DIM_X as usize;
    let hd4 = (head_dim as usize) / 4usize;
    let nh = n_heads as usize;
    let splits_u = n_splits as usize;
    let bh = b * nh + h;

    let mut m_max = f32::new(-1.0e30);
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        if partial_ml[ml_base + 1usize] > 0.0f32 {
            m_max = f32::max(m_max, partial_ml[ml_base]);
        }
    }

    let mut sum_l = 0.0f32;
    for sp in 0..splits_u {
        let ml_base = (bh * splits_u + sp) * 2usize;
        let l_sp = partial_ml[ml_base + 1usize];
        if l_sp > 0.0f32 {
            sum_l += f32::exp2(partial_ml[ml_base] - m_max) * l_sp;
        }
    }

    let inv_l = select(sum_l > 0.0f32, 1.0f32 / sum_l, 0.0f32);
    let inv_v = Vector::<f32, Const<4>>::new(inv_l);
    let o_base = bh * hd4;
    let mut d4 = tid;
    while d4 < hd4 {
        let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
        for sp in 0..splits_u {
            let ml_base = (bh * splits_u + sp) * 2usize;
            let l_sp = partial_ml[ml_base + 1usize];
            if l_sp > 0.0f32 {
                let w = Vector::<f32, Const<4>>::new(f32::exp2(partial_ml[ml_base] - m_max));
                let p_base = (bh * splits_u + sp) * hd4;
                acc = fma(w, partial_out[p_base + d4], acc);
            }
        }
        out[o_base + d4] = acc * inv_v;
        d4 += pdim;
    }
}

/// Apple Silicon `cmma8` (`8x8x8` `simdgroup_matrix`) tiled causal/windowed prefill attention for
/// Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, `K4V2`, `head_dim == 128`).
///
/// Uses `16` query rows × `32` KV positions per `128`-thread (`4`-simdgroup) threadgroup with
/// `25.44 KiB <= 32 KiB` threadgroup memory. Supports sliding window (`window_size`), attention
/// `sinks`, and asymmetric `V` (`v_bits in {4, 3, 2}`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(crate) fn flash_attention_kv_rot_prefill_cmma8_hd128_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    batch: u32,
    #[comptime] v_bits: u32,
    #[comptime] has_sinks: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 16usize;
    let h = CUBE_POS_Y as usize;

    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let k_rstride = k_row_stride_u32 as usize;
    let v_rstride = v_row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let scale_log2 = scale * LOG2_E;

    // 26,048 B total <= 32,768 B Apple Silicon threadgroup memory limit.
    let mut sh_q = Shared::<[f16]>::new_slice(16usize * 136usize);
    // Reused as K[32 x 136] (4,352 f16s) for Q@K^T, then V^T[128 x 36] (4,608 f16s) for P@V.
    let mut sh_kv = Shared::<[f16]>::new_slice(128usize * 36usize);
    let mut sh_o = Shared::<[f32]>::new_slice(16usize * 128usize);
    let mut sh_s = Shared::<[f32]>::new_slice(16usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(16usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 64usize);
    let mut sh_m = Shared::<[f32]>::new_slice(16usize);
    let mut sh_l = Shared::<[f32]>::new_slice(16usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(16usize);

    // Load Q[16 x 128] into sh_q (f16) and zero sh_o (16 elements per thread across 128 threads).
    #[unroll]
    for e in 0..16usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        sh_q[qr * 136usize + qd] = if gb < batch_u {
            f16::cast_from(q_rot[(gb * nh + h) * 128usize + qd])
        } else {
            f16::new(0.0)
        };
        sh_o[idx] = 0.0f32;
    }
    if tid < 16usize {
        if comptime!(has_sinks) {
            sh_m[tid] = sinks[h] * LOG2_E;
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30);
            sh_l[tid] = 0.0f32;
        }
    }
    sync_cube();

    let max_b = if b_base + 15usize < batch_u {
        b_base + 15usize
    } else {
        batch_u - 1usize
    };
    let max_kv = pos_s + max_b + 1usize;
    let first_kv_len = pos_s + b_base + 1usize;
    let mut t_base = if win > 0usize && first_kv_len > win {
        first_kv_len - win
    } else {
        0usize
    };

    let qm = p / 2usize;
    let kn_half = p % 2usize;
    let dn_grp = p % 2usize;
    let tmp_base = p * 64usize;

    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    // Thread mapping for dequantizing 32 KV rows (16 rows/pass, 8 threads/row):
    // - Q4: 4 blocks x 2 pairs/block (8 elems lo + 8 elems hi = 16 elems/thread)
    // - Q3/Q2: 4 blocks x 2 halves/block (16 contiguous elems/thread, unrolled, pre-scaled centroids)
    let kv_r_in = tid / 8usize;
    let kv_sub = tid % 8usize;
    let kv_blk = kv_sub / 2usize;
    let kv_pair = kv_sub % 2usize;
    let kv_sc_shift = (kv_blk * 8usize) as u32;
    let kv_w_base = 1usize + kv_blk * 4usize + kv_pair * 2usize;
    let kv_d_lo = kv_blk * 32usize + kv_pair * 8usize;
    let kv_d_hi = kv_blk * 32usize + 16usize + kv_pair * 8usize;
    let av_d_base = kv_blk * 32usize + kv_pair * 16usize;
    let av_half_sh = (kv_pair * 16usize) as u32;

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
                let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * k_rstride;
                let s = unpack_ue5m3(k_cache[row_base] >> kv_sc_shift);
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
                            f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                        sh_kv[sh_row + kv_d_hi + e_off] =
                            f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                    }
                }
            } else {
                let z = f16::new(0.0);
                #[unroll]
                for e in 0..8usize {
                    sh_kv[sh_row + kv_d_lo + e] = z;
                    sh_kv[sh_row + kv_d_hi + e] = z;
                }
            }
        }
        sync_cube();

        // 2. Scores S = (Q[16 x 128] @ K^T[128 x 32]) * scale_log2 -> sh_s[16 x 32].
        let c0 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let c1 = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let q_row_off = (qm * 8usize) * 136usize;
        let k0_row_off = (kn_half * 16usize) * 136usize;
        let k1_row_off = (kn_half * 16usize + 8usize) * 136usize;
        #[unroll]
        for d_sub in 0..16usize {
            let d_off = d_sub * 8usize;
            cmma::load(&mut a_mat, sh_q.slice(q_row_off + d_off, 2176usize), 136u32);
            cmma::load(
                &mut b0_mat,
                sh_kv.slice(k0_row_off + d_off, 4608usize),
                136u32,
            );
            cmma::load(
                &mut b1_mat,
                sh_kv.slice(k1_row_off + d_off, 4608usize),
                136u32,
            );
            cmma::execute(&a_mat, &b0_mat, &c0, &c0);
            cmma::execute(&a_mat, &b1_mat, &c1, &c1);
        }
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c0,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = qm * 8usize + (idx / 8usize);
            let sc = kn_half * 16usize + (idx % 8usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_plane();
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c1,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = qm * 8usize + (idx / 8usize);
            let sc = kn_half * 16usize + 8usize + (idx % 8usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_cube();

        // 3. Causal + sliding-window online log2 softmax per Q row (16 rows x 8 threads/row = 128).
        {
            let r = tid / 8usize;
            let t_in_row = tid % 8usize;
            let gb = b_base + r;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let t_win_q = if win > 0usize && pos_q + 1usize > win {
                pos_q + 1usize - win
            } else {
                0usize
            };
            let s_row = r * 32usize;
            let j_base = t_in_row * 4usize;
            let mut m_loc = f32::new(-1.0e30);
            #[unroll]
            for jj in 0..4usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid && (kv_pos < max_kv) && (kv_pos >= t_win_q) && (kv_pos <= pos_q);
                let val = select(ok, sh_s[s_row + j], f32::new(-1.0e30));
                m_loc = f32::max(m_loc, val);
            }
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 4u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 2u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 1u32));

            let m_old = sh_m[r];
            let m_new = f32::max(m_old, m_loc);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp2(m_old - m_new), 0.0f32);
            let m_new_valid = m_new > -1.0e29_f32;

            let mut l_tile = 0.0f32;
            #[unroll]
            for jj in 0..4usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid
                    && m_new_valid
                    && (kv_pos < max_kv)
                    && (kv_pos >= t_win_q)
                    && (kv_pos <= pos_q);
                let p_val = select(ok, f32::exp2(sh_s[s_row + j] - m_new), 0.0f32);
                sh_p[s_row + j] = f16::cast_from(p_val);
                l_tile += p_val;
            }
            l_tile += plane_shuffle_xor(l_tile, 4u32);
            l_tile += plane_shuffle_xor(l_tile, 2u32);
            l_tile += plane_shuffle_xor(l_tile, 1u32);

            if t_in_row == 0usize {
                sh_alpha[r] = alpha;
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + l_tile;
            }
        }
        sync_cube();

        // 4. Rescale sh_o by alpha AND dequantize V transposed into sh_kv[d * 36 + tk].
        #[unroll]
        for e in 0..16usize {
            let idx = e * 128usize + tid;
            let qr = idx / 128usize;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }
        if comptime!(v_bits == 4u32) {
            #[unroll]
            for pass in 0..2usize {
                let tk = pass * 16usize + kv_r_in;
                let kv_pos = t_base + tk;
                if kv_pos < max_kv {
                    let blk_idx = kv_pos / bs;
                    let slot = kv_pos % bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                    let s = unpack_ue5m3(v_cache[row_base] >> kv_sc_shift);
                    #[unroll]
                    for wi in 0..2usize {
                        let word = v_cache[row_base + kv_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                            let nib_l = byte & 0x0Fu32;
                            let nib_h = byte >> 4u32;
                            let e_off = wi * 4usize + bi;
                            sh_kv[(kv_d_lo + e_off) * 36usize + tk] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                            sh_kv[(kv_d_hi + e_off) * 36usize + tk] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                        }
                    }
                } else {
                    let z = f16::new(0.0);
                    #[unroll]
                    for e in 0..8usize {
                        sh_kv[(kv_d_lo + e) * 36usize + tk] = z;
                        sh_kv[(kv_d_hi + e) * 36usize + tk] = z;
                    }
                }
            }
        } else {
            #[unroll]
            for pass in 0..2usize {
                let tk = pass * 16usize + kv_r_in;
                let kv_pos = t_base + tk;
                if kv_pos < max_kv {
                    let blk_idx = kv_pos / bs;
                    let slot = kv_pos % bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                    let vs = unpack_ue5m3(v_cache[row_base]);
                    if comptime!(v_bits == 3u32) {
                        let pb = row_base + 1usize + kv_blk * 3usize;
                        let w2 = v_cache[pb] >> av_half_sh;
                        let w1 = v_cache[pb + 1usize] >> av_half_sh;
                        let w0 = v_cache[pb + 2usize] >> av_half_sh;
                        let m0 = 0.2451f32 * vs;
                        let m1 = 0.7560f32 * vs;
                        let m2 = 1.3440f32 * vs;
                        let m3 = 2.1519f32 * vs;
                        #[unroll]
                        for i in 0..16usize {
                            let sh_i = i as u32;
                            let sign_pos = ((w2 >> sh_i) & 1u32) != 0u32;
                            let lo2 = (((w1 >> sh_i) & 1u32) << 1u32) | ((w0 >> sh_i) & 1u32);
                            let mag_idx = select(sign_pos, lo2, 3u32 - lo2);
                            let m01 = select(mag_idx == 0u32, m0, m1);
                            let m23 = select(mag_idx == 2u32, m2, m3);
                            let mag = select(mag_idx < 2u32, m01, m23);
                            sh_kv[(av_d_base + i) * 36usize + tk] =
                                f16::cast_from(select(sign_pos, mag, -mag));
                        }
                    } else {
                        let pb = row_base + 1usize + kv_blk * 2usize;
                        let w1 = v_cache[pb] >> av_half_sh;
                        let w0 = v_cache[pb + 1usize] >> av_half_sh;
                        let m_in = 0.4528f32 * vs;
                        let m_out = 1.5104f32 * vs;
                        #[unroll]
                        for i in 0..16usize {
                            let sh_i = i as u32;
                            let b1 = (w1 >> sh_i) & 1u32;
                            let b0 = (w0 >> sh_i) & 1u32;
                            let sign_pos = b1 != 0u32;
                            let is_outer = b1 == b0;
                            let mag = select(is_outer, m_out, m_in);
                            sh_kv[(av_d_base + i) * 36usize + tk] =
                                f16::cast_from(select(sign_pos, mag, -mag));
                        }
                    }
                } else {
                    let z = f16::new(0.0);
                    #[unroll]
                    for i in 0..16usize {
                        sh_kv[(av_d_base + i) * 36usize + tk] = z;
                    }
                }
            }
        }
        sync_cube();

        // 5. Accumulate O += P[16 x 32] @ V[32 x 128] (4 pairs of 8x8 tiles per simdgroup).
        let p_row_off = (qm * 8usize) * 32usize;
        #[unroll]
        for d_pair in 0..4usize {
            let d0 = dn_grp * 64usize + d_pair * 16usize;
            let c_o0 = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            let c_o1 = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                8usize,
                8usize,
                8usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_sub * 8usize;
                cmma::load(&mut a_mat, sh_p.slice(p_row_off + k_off, 512usize), 32u32);
                cmma::load(
                    &mut b0_mat,
                    sh_kv.slice(d0 * 36usize + k_off, 4608usize),
                    36u32,
                );
                cmma::load(
                    &mut b1_mat,
                    sh_kv.slice((d0 + 8usize) * 36usize + k_off, 4608usize),
                    36u32,
                );
                cmma::execute(&a_mat, &b0_mat, &c_o0, &c_o0);
                cmma::execute(&a_mat, &b1_mat, &c_o1, &c_o1);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                &c_o0,
                8u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..2usize {
                let idx = lane + e * 32usize;
                let orow = qm * 8usize + (idx / 8usize);
                let ocol = d0 + (idx % 8usize);
                sh_o[orow * 128usize + ocol] += sh_tmp[tmp_base + idx];
            }
            sync_plane();
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                &c_o1,
                8u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..2usize {
                let idx = lane + e * 32usize;
                let orow = qm * 8usize + (idx / 8usize);
                let ocol = d0 + 8usize + (idx % 8usize);
                sh_o[orow * 128usize + ocol] += sh_tmp[tmp_base + idx];
            }
            sync_plane();
        }
        sync_cube();

        t_base += 32usize;
    }

    // 6. Normalize sh_o / sh_l and write out[(b_base + r) * nh * 128 + h * 128 + d].
    #[unroll]
    for e in 0..16usize {
        let idx = e * 128usize + tid;
        let qr = idx / 128usize;
        let qd = idx % 128usize;
        let gb = b_base + qr;
        if gb < batch_u {
            let l_val = sh_l[qr];
            let inv_l = select(l_val > 0.0f32, 1.0f32 / l_val, 0.0f32);
            out[(gb * nh + h) * 128usize + qd] = sh_o[idx] * inv_l;
        }
    }
}

/// Apple Silicon `cmma8` (`8x8x8` `simdgroup_matrix`) tiled causal/windowed prefill attention
/// for Hadamard-rotated KV caches (`KV_Q4_H`, `K4V3`, `K4V2`) at `head_dim = 256` (`hd_chunks = 2`,
/// `21.72 KiB <= 32 KiB`) and `head_dim = 512` (`hd_chunks = 4`, `29.72 KiB <= 32 KiB`).
///
/// Streams `Q`, `K`, and `V` in `128`-dim chunks per `8 x 32` (`8` Q rows × `32` KV positions)
/// tile across `4` Wave32 simdgroups (`CubeDim = 128`) while keeping the full `O[8 x head_dim]`
/// accumulator in FP32 threadgroup memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(crate) fn flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel(
    q_rot: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    v_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    k_row_stride_u32: u32,
    v_row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    batch: u32,
    #[comptime] hd_chunks: usize,
    #[comptime] v_bits: u32,
    #[comptime] has_sinks: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let b_base = (CUBE_POS_X as usize) * 8usize;
    let h = CUBE_POS_Y as usize;

    let hd = comptime!(hd_chunks * 128usize);
    let nh = n_heads as usize;
    let nkv = n_kv_heads as usize;
    let kv_h = h / (nh / nkv);
    let bs = block_size as usize;
    let k_rstride = k_row_stride_u32 as usize;
    let v_rstride = v_row_stride_u32 as usize;
    let batch_u = batch as usize;
    let pos_s = pos_start as usize;
    let win = window_size as usize;
    let scale_log2 = scale * LOG2_E;

    // 22,240 B (hd=256) or 30,432 B (hd=512) <= 32,768 B Apple Silicon threadgroup limit.
    let mut sh_q = Shared::<[f16]>::new_slice(8usize * 136usize);
    let mut sh_kv = Shared::<[f16]>::new_slice(128usize * 36usize);
    let mut sh_o = Shared::<[f32]>::new_slice(comptime!(8usize * hd_chunks * 128usize));
    let mut sh_s = Shared::<[f32]>::new_slice(8usize * 32usize);
    let mut sh_p = Shared::<[f16]>::new_slice(8usize * 32usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(4usize * 64usize);
    let mut sh_m = Shared::<[f32]>::new_slice(8usize);
    let mut sh_l = Shared::<[f32]>::new_slice(8usize);
    let mut sh_alpha = Shared::<[f32]>::new_slice(8usize);

    #[unroll]
    for e in 0..comptime!(8usize * hd_chunks) {
        sh_o[e * 128usize + tid] = 0.0f32;
    }
    if tid < 8usize {
        if comptime!(has_sinks) {
            sh_m[tid] = sinks[h] * LOG2_E;
            sh_l[tid] = 1.0f32;
        } else {
            sh_m[tid] = f32::new(-1.0e30);
            sh_l[tid] = 0.0f32;
        }
    }
    sync_cube();

    let max_b = if b_base + 7usize < batch_u {
        b_base + 7usize
    } else {
        batch_u - 1usize
    };
    let max_kv = pos_s + max_b + 1usize;
    let first_kv_len = pos_s + b_base + 1usize;
    let mut t_base = if win > 0usize && first_kv_len > win {
        first_kv_len - win
    } else {
        0usize
    };

    let tmp_base = p * 64usize;
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };

    // 8 threads/row × 2 passes = 32 KV rows for each 128-dim chunk.
    let kv_r_in = tid / 8usize;
    let kv_sub = tid % 8usize;
    let kv_blk = kv_sub / 2usize;
    let kv_pair = kv_sub % 2usize;
    let kv_sc_shift = (kv_blk * 8usize) as u32;
    let kv_d_lo = kv_blk * 32usize + kv_pair * 8usize;
    let kv_d_hi = kv_blk * 32usize + 16usize + kv_pair * 8usize;
    let av_d_base = kv_blk * 32usize + kv_pair * 16usize;
    let av_half_sh = (kv_pair * 16usize) as u32;
    let k_scale_words = comptime!(hd_chunks);

    while t_base < max_kv {
        // 1+2. Stream Q_chunk[8 x 128] and K_chunk[32 x 128] across `hd_chunks` to accumulate S[8 x 32].
        // Simdgroup `p` (0..4) owns the 8x8 tile for K columns `[p*8 .. p*8 + 8]`.
        let c_s = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let k_row_off = (p * 8usize) * 136usize;

        #[unroll]
        for dc in 0..comptime!(hd_chunks) {
            let d_chunk_off = dc * 128usize;
            // Load Q_chunk[8 x 128] (8 elems/thread).
            #[unroll]
            for e in 0..8usize {
                let idx = e * 128usize + tid;
                let qr = idx / 128usize;
                let qd = idx % 128usize;
                let gb = b_base + qr;
                sh_q[qr * 136usize + qd] = if gb < batch_u {
                    f16::cast_from(q_rot[(gb * nh + h) * hd + d_chunk_off + qd])
                } else {
                    f16::new(0.0)
                };
            }
            // Dequantize K_chunk[32 x 128] into sh_kv[tk * 136 + d].
            let k_w_base = k_scale_words + (dc * 4usize + kv_blk) * 4usize + kv_pair * 2usize;
            #[unroll]
            for pass in 0..2usize {
                let tk = pass * 16usize + kv_r_in;
                let kv_pos = t_base + tk;
                let sh_row = tk * 136usize;
                if kv_pos < max_kv {
                    let blk_idx = kv_pos / bs;
                    let slot = kv_pos % bs;
                    let phys_blk = block_table[blk_idx] as usize;
                    let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * k_rstride;
                    let s = unpack_ue5m3(k_cache[row_base + dc] >> kv_sc_shift);
                    #[unroll]
                    for wi in 0..2usize {
                        let word = k_cache[row_base + k_w_base + wi];
                        #[unroll]
                        for bi in 0..4usize {
                            let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                            let nib_l = byte & 0x0Fu32;
                            let nib_h = byte >> 4u32;
                            let e_off = wi * 4usize + bi;
                            sh_kv[sh_row + kv_d_lo + e_off] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                            sh_kv[sh_row + kv_d_hi + e_off] =
                                f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                        }
                    }
                } else {
                    let z = f16::new(0.0);
                    #[unroll]
                    for e in 0..8usize {
                        sh_kv[sh_row + kv_d_lo + e] = z;
                        sh_kv[sh_row + kv_d_hi + e] = z;
                    }
                }
            }
            sync_cube();

            #[unroll]
            for d_sub in 0..16usize {
                let d_off = d_sub * 8usize;
                cmma::load(&mut a_mat, sh_q.slice(d_off, 1088usize), 136u32);
                cmma::load(
                    &mut b0_mat,
                    sh_kv.slice(k_row_off + d_off, 4608usize),
                    136u32,
                );
                cmma::execute(&a_mat, &b0_mat, &c_s, &c_s);
            }
            sync_cube();
        }

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
            &c_s,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..2usize {
            let idx = lane + e * 32usize;
            let sr = idx / 8usize;
            let sc = p * 8usize + (idx % 8usize);
            sh_s[sr * 32usize + sc] = sh_tmp[tmp_base + idx] * scale_log2;
        }
        sync_cube();

        // 3. Causal + sliding-window online log2 softmax per Q row (8 rows x 16 threads/row = 128).
        {
            let r = tid / 16usize;
            let t_in_row = tid % 16usize;
            let gb = b_base + r;
            let row_valid = gb < batch_u;
            let pos_q = pos_s + gb;
            let t_win_q = if win > 0usize && pos_q + 1usize > win {
                pos_q + 1usize - win
            } else {
                0usize
            };
            let s_row = r * 32usize;
            let j_base = t_in_row * 2usize;
            let mut m_loc = f32::new(-1.0e30);
            #[unroll]
            for jj in 0..2usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid && (kv_pos < max_kv) && (kv_pos >= t_win_q) && (kv_pos <= pos_q);
                let val = select(ok, sh_s[s_row + j], f32::new(-1.0e30));
                m_loc = f32::max(m_loc, val);
            }
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 8u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 4u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 2u32));
            m_loc = f32::max(m_loc, plane_shuffle_xor(m_loc, 1u32));

            let m_old = sh_m[r];
            let m_new = f32::max(m_old, m_loc);
            let old_valid = m_old > -1.0e29_f32;
            let alpha = select(old_valid, f32::exp2(m_old - m_new), 0.0f32);
            let m_new_valid = m_new > -1.0e29_f32;

            let mut l_tile = 0.0f32;
            #[unroll]
            for jj in 0..2usize {
                let j = j_base + jj;
                let kv_pos = t_base + j;
                let ok = row_valid
                    && m_new_valid
                    && (kv_pos < max_kv)
                    && (kv_pos >= t_win_q)
                    && (kv_pos <= pos_q);
                let p_val = select(ok, f32::exp2(sh_s[s_row + j] - m_new), 0.0f32);
                sh_p[s_row + j] = f16::cast_from(p_val);
                l_tile += p_val;
            }
            l_tile += plane_shuffle_xor(l_tile, 8u32);
            l_tile += plane_shuffle_xor(l_tile, 4u32);
            l_tile += plane_shuffle_xor(l_tile, 2u32);
            l_tile += plane_shuffle_xor(l_tile, 1u32);

            if t_in_row == 0usize {
                sh_alpha[r] = alpha;
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + l_tile;
            }
        }
        sync_cube();

        // 4. Rescale sh_o[8 x hd] by alpha.
        #[unroll]
        for e in 0..comptime!(8usize * hd_chunks) {
            let idx = e * 128usize + tid;
            let qr = idx / hd;
            sh_o[idx] = sh_o[idx] * sh_alpha[qr];
        }

        // 5. Stream V_chunk[32 x 128] transposed into sh_kv[d * 36 + tk] and accumulate O += P @ V.
        #[unroll]
        for dc in 0..comptime!(hd_chunks) {
            let d_chunk_off = dc * 128usize;
            if comptime!(v_bits == 4u32) {
                let v_w_base = k_scale_words + (dc * 4usize + kv_blk) * 4usize + kv_pair * 2usize;
                #[unroll]
                for pass in 0..2usize {
                    let tk = pass * 16usize + kv_r_in;
                    let kv_pos = t_base + tk;
                    if kv_pos < max_kv {
                        let blk_idx = kv_pos / bs;
                        let slot = kv_pos % bs;
                        let phys_blk = block_table[blk_idx] as usize;
                        let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                        let s = unpack_ue5m3(v_cache[row_base + dc] >> kv_sc_shift);
                        #[unroll]
                        for wi in 0..2usize {
                            let word = v_cache[row_base + v_w_base + wi];
                            #[unroll]
                            for bi in 0..4usize {
                                let byte = (word >> ((bi * 8usize) as u32)) & 0xFFu32;
                                let nib_l = byte & 0x0Fu32;
                                let nib_h = byte >> 4u32;
                                let e_off = wi * 4usize + bi;
                                sh_kv[(kv_d_lo + e_off) * 36usize + tk] =
                                    f16::cast_from(s * u4_to_signed_f32_magic(nib_l));
                                sh_kv[(kv_d_hi + e_off) * 36usize + tk] =
                                    f16::cast_from(s * u4_to_signed_f32_magic(nib_h));
                            }
                        }
                    } else {
                        let z = f16::new(0.0);
                        #[unroll]
                        for e in 0..8usize {
                            sh_kv[(kv_d_lo + e) * 36usize + tk] = z;
                            sh_kv[(kv_d_hi + e) * 36usize + tk] = z;
                        }
                    }
                }
            } else {
                let dc_sc_shift = (dc * 8usize) as u32;
                let sub_blk = dc * 4usize + kv_blk;
                #[unroll]
                for pass in 0..2usize {
                    let tk = pass * 16usize + kv_r_in;
                    let kv_pos = t_base + tk;
                    if kv_pos < max_kv {
                        let blk_idx = kv_pos / bs;
                        let slot = kv_pos % bs;
                        let phys_blk = block_table[blk_idx] as usize;
                        let row_base = ((phys_blk * bs + slot) * nkv + kv_h) * v_rstride;
                        let vs = unpack_ue5m3(v_cache[row_base] >> dc_sc_shift);
                        if comptime!(v_bits == 3u32) {
                            let pb = row_base + 1usize + sub_blk * 3usize;
                            let w2 = v_cache[pb] >> av_half_sh;
                            let w1 = v_cache[pb + 1usize] >> av_half_sh;
                            let w0 = v_cache[pb + 2usize] >> av_half_sh;
                            let m0 = 0.2451f32 * vs;
                            let m1 = 0.7560f32 * vs;
                            let m2 = 1.3440f32 * vs;
                            let m3 = 2.1519f32 * vs;
                            #[unroll]
                            for i in 0..16usize {
                                let sh_i = i as u32;
                                let sign_pos = ((w2 >> sh_i) & 1u32) != 0u32;
                                let lo2 = (((w1 >> sh_i) & 1u32) << 1u32) | ((w0 >> sh_i) & 1u32);
                                let mag_idx = select(sign_pos, lo2, 3u32 - lo2);
                                let m01 = select(mag_idx == 0u32, m0, m1);
                                let m23 = select(mag_idx == 2u32, m2, m3);
                                let mag = select(mag_idx < 2u32, m01, m23);
                                sh_kv[(av_d_base + i) * 36usize + tk] =
                                    f16::cast_from(select(sign_pos, mag, -mag));
                            }
                        } else {
                            let pb = row_base + 1usize + sub_blk * 2usize;
                            let w1 = v_cache[pb] >> av_half_sh;
                            let w0 = v_cache[pb + 1usize] >> av_half_sh;
                            let m_in = 0.4528f32 * vs;
                            let m_out = 1.5104f32 * vs;
                            #[unroll]
                            for i in 0..16usize {
                                let sh_i = i as u32;
                                let b1 = (w1 >> sh_i) & 1u32;
                                let b0 = (w0 >> sh_i) & 1u32;
                                let sign_pos = b1 != 0u32;
                                let is_outer = b1 == b0;
                                let mag = select(is_outer, m_out, m_in);
                                sh_kv[(av_d_base + i) * 36usize + tk] =
                                    f16::cast_from(select(sign_pos, mag, -mag));
                            }
                        }
                    } else {
                        let z = f16::new(0.0);
                        #[unroll]
                        for i in 0..16usize {
                            sh_kv[(av_d_base + i) * 36usize + tk] = z;
                        }
                    }
                }
            }
            sync_cube();

            // Simdgroup `p` (0..4) owns 8 Q rows × 32 D cols (`d0 = p * 32`, 2 pairs of 8x8 tiles).
            #[unroll]
            for d_pair in 0..2usize {
                let d0 = p * 32usize + d_pair * 16usize;
                let c_o0 = cmma::Matrix::<f32>::from_value(
                    MatrixIdent::Accumulator,
                    8usize,
                    8usize,
                    8usize,
                    MatrixLayout::Undefined,
                    0.0f32,
                );
                let c_o1 = cmma::Matrix::<f32>::from_value(
                    MatrixIdent::Accumulator,
                    8usize,
                    8usize,
                    8usize,
                    MatrixLayout::Undefined,
                    0.0f32,
                );
                #[unroll]
                for k_sub in 0..4usize {
                    let k_off = k_sub * 8usize;
                    cmma::load(&mut a_mat, sh_p.slice(k_off, 256usize), 32u32);
                    cmma::load(
                        &mut b0_mat,
                        sh_kv.slice(d0 * 36usize + k_off, 4608usize),
                        36u32,
                    );
                    cmma::load(
                        &mut b1_mat,
                        sh_kv.slice((d0 + 8usize) * 36usize + k_off, 4608usize),
                        36u32,
                    );
                    cmma::execute(&a_mat, &b0_mat, &c_o0, &c_o0);
                    cmma::execute(&a_mat, &b1_mat, &c_o1, &c_o1);
                }
                cmma::store(
                    sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                    &c_o0,
                    8u32,
                    MatrixLayout::RowMajor,
                );
                sync_plane();
                #[unroll]
                for e in 0..2usize {
                    let idx = lane + e * 32usize;
                    let orow = idx / 8usize;
                    let ocol = d_chunk_off + d0 + (idx % 8usize);
                    sh_o[orow * hd + ocol] += sh_tmp[tmp_base + idx];
                }
                sync_plane();
                cmma::store(
                    sh_tmp.slice_mut(tmp_base, tmp_base + 64usize),
                    &c_o1,
                    8u32,
                    MatrixLayout::RowMajor,
                );
                sync_plane();
                #[unroll]
                for e in 0..2usize {
                    let idx = lane + e * 32usize;
                    let orow = idx / 8usize;
                    let ocol = d_chunk_off + d0 + 8usize + (idx % 8usize);
                    sh_o[orow * hd + ocol] += sh_tmp[tmp_base + idx];
                }
                sync_plane();
            }
            sync_cube();
        }

        t_base += 32usize;
    }

    // 6. Normalize sh_o / sh_l and write out[(b_base + r) * nh * hd + h * hd + d].
    #[unroll]
    for e in 0..comptime!(8usize * hd_chunks) {
        let idx = e * 128usize + tid;
        let qr = idx / hd;
        let qd = idx % hd;
        let gb = b_base + qr;
        if gb < batch_u {
            let l_val = sh_l[qr];
            let inv_l = select(l_val > 0.0f32, 1.0f32 / l_val, 0.0f32);
            out[(gb * nh + h) * hd + qd] = sh_o[idx] * inv_l;
        }
    }
}

/// Launch the Apple Silicon `cmma8` (`8x8x8`) tiled prefill kernel for rotated KV caches
/// (`KV_Q4_H`, `K4V3`, `K4V2`) across `head_dim in {128, 256, 512}`.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attention_kv_rot_metal_prefill(
    dev: &Device,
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
    k_row_stride_u32: usize,
    v_row_stride_u32: usize,
    scale: f32,
    window_size: usize,
    sinks: Option<&GpuBuffer>,
    v_bits: u32,
) -> bool {
    if !kv_attn_enabled()
        || dev.profile.backend_name != "metal-native"
        || !dev.supports_cmma8_f16_f32
        || dev.profile.plane_dim != 32
        || !matches!(v_bits, 2..=4)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }
    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();
    if head_dim == 128 {
        if batch < 16 || dev.profile.max_shared_mem_bytes < METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES {
            return false;
        }
        unsafe {
            flash_attention_kv_rot_prefill_cmma8_hd128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(16) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                batch as u32,
                v_bits,
                has_sinks,
            );
        }
        dev.record_launch();
        return true;
    }
    if matches!(head_dim, 256 | 512) && batch >= 8 {
        let req_shmem = if head_dim == 256 {
            METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES
        } else {
            METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES
        };
        if dev.profile.max_shared_mem_bytes < req_shmem {
            return false;
        }
        let hd_chunks = head_dim / 128;
        unsafe {
            flash_attention_kv_rot_prefill_cmma8_hd256_512_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch.div_ceil(8) as u32, n_heads as u32, 1),
                CubeDim::new_1d(128),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                batch as u32,
                hd_chunks,
                v_bits,
                has_sinks,
            );
        }
        dev.record_launch();
        return true;
    }
    false
}

/// Launch the register-only (`0 B` shmem) GQA-grouped Wave32 Metal rotated KV attention kernel
/// for `KV_Q4_H` (`v_bits = 4`), `K4V3` (`v_bits = 3`), or `K4V2` (`v_bits = 2`) across
/// `head_dim in {128, 256, 512}`.
///
/// When `n_splits <= 1`, writes normalized output directly to `out_rot` in a single pass with
/// zero scratch buffers and zero reduction launch.
#[allow(clippy::too_many_arguments)]
pub fn try_flash_attention_kv_rot_metal_decode(
    dev: &Device,
    q_rot: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    partial_out: Option<&GpuBuffer>,
    partial_ml: Option<&GpuBuffer>,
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
    sinks: Option<&GpuBuffer>,
    v_bits: u32,
) -> bool {
    if !kv_attn_enabled()
        || dev.profile.backend_name != "metal-native"
        || dev.profile.plane_dim != 32
        || !matches!(head_dim, 128 | 256 | 512)
        || !matches!(v_bits, 2..=4)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }

    // For `KV_Q4_H` (`v_bits == 4`) Split-K at `head_dim == 128`, `q4h.rs` already provides a
    // dedicated explicit-register GQA kernel (`0.244 ms` on Apple M4); delegate that case to it
    // while using our register-only GQA kernel for `n_splits == 1` direct decode, `hd = 256/512`,
    // and all asymmetric `K4V3`/`K4V2` decode shapes.
    if head_dim == 128 && v_bits == 4 && n_splits >= 2 {
        return false;
    }

    let n_blk = head_dim / 32;
    let gqa = n_heads / n_kv_heads;
    let gqa_grp = select_metal_kv_gqa_group(head_dim, gqa);
    let sink_buf = sinks.unwrap_or(q_rot);
    let has_sinks = sinks.is_some();

    if n_splits >= 2
        && out_rot.len.is_multiple_of(4)
        && let (Some(p_out), Some(p_ml)) = (partial_out, partial_ml)
        && p_out.len.is_multiple_of(4)
    {
        let pack_splits = if n_splits >= 4 && n_splits.is_multiple_of(4) {
            4usize
        } else if n_splits >= 2 && n_splits.is_multiple_of(2) {
            2usize
        } else {
            1usize
        };
        unsafe {
            flash_attention_kv_rot_metal_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(
                    batch as u32,
                    (n_heads / gqa_grp) as u32,
                    (n_splits / pack_splits) as u32,
                ),
                CubeDim::new_1d((pack_splits * 32) as u32),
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
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                n_splits as u32,
                n_blk,
                gqa_grp,
                v_bits,
                has_sinks,
                false,
                pack_splits,
            );
            flash_attention_kv_rot_reduce_metal_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, n_heads as u32, 1),
                CubeDim::new_1d(32),
                p_out.as_vec4_arg(),
                p_ml.as_arg(),
                out_rot.as_vec4_arg(),
                n_heads as u32,
                head_dim as u32,
                n_splits as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        true
    } else {
        unsafe {
            flash_attention_kv_rot_metal_gqa_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, (n_heads / gqa_grp) as u32, 1),
                CubeDim::new_1d(32),
                q_rot.as_arg(),
                block_table.as_arg(),
                k_cache.as_arg(),
                v_cache.as_arg(),
                sink_buf.as_arg(),
                out_rot.as_arg(),
                out_rot.as_arg(),
                pos_start as u32,
                n_heads as u32,
                n_kv_heads as u32,
                block_size as u32,
                k_row_stride_u32 as u32,
                v_row_stride_u32 as u32,
                window_size as u32,
                scale,
                1u32,
                n_blk,
                gqa_grp,
                v_bits,
                has_sinks,
                true,
                1usize,
            );
        }
        dev.record_launch();
        true
    }
}
