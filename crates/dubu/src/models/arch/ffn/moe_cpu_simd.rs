//! Rayon-parallel, SIMD-vectorized CPU MoE expert evaluation directly over
//! [`HostSpilledMoeProj`] host RAM backing slices.
//!
//! Eliminates PCIe H2D expert weight staging for cold/spilled MoE experts on
//! discrete GPUs during decode and low-batch inference. Only the small
//! `[batch, in_dim]` activations and `[batch, k]` routing tensors cross PCIe.

use crate::core::DType;
use crate::core::quant::dequantize_row;
use crate::core::rowquad::{fwht_blocks32, ue5m3_to_f32};
use crate::kernels::Device;
use crate::models::arch::packed_moe::{HostMoeLayout, HostSpilledMoeProj};
use crate::models::config::FfnActivation;
use half::f16;
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `act_kind` tag for GeGLU (matching `moe/mod.rs` slots `0..=5` without collision).
pub const ACT_KIND_GEGLU: u32 = 6;

/// Pure decision helper for hybrid CPU MoE dispatch.
#[inline]
pub(crate) fn should_use_hybrid_cpu_moe_for(unified_memory: bool, env_val: Option<&str>) -> bool {
    match env_val {
        Some("0") => false,
        Some("1") => true,
        _ => !unified_memory,
    }
}

/// Whether `HostSpilled` MoE expert trios should evaluate directly on CPU with
/// Rayon + SIMD instead of staging active experts over PCIe to the GPU.
///
/// - `DUBU_HYBRID_CPU_MOE=0` forces GPU staging.
/// - `DUBU_HYBRID_CPU_MOE=1` forces hybrid CPU MoE.
/// - Default: enabled on discrete GPUs (`!dev.profile.unified_memory`), disabled
///   on UMA platforms (Strix Halo, Apple Silicon, Snapdragon X).
pub fn should_use_hybrid_cpu_moe(dev: &Device) -> bool {
    let env_val = std::env::var("DUBU_HYBRID_CPU_MOE").ok();
    should_use_hybrid_cpu_moe_for(dev.profile.unified_memory, env_val.as_deref())
}

/// Overflow-safe `tanh(x)` matching `crate::kernels::activation::tanh_safe`.
#[inline]
pub(crate) fn tanh_safe(x: f32) -> f32 {
    let ax = x.abs();
    let e = (-2.0f32 * ax).exp();
    let mag = (1.0f32 - e) / (1.0f32 + e);
    if x < 0.0f32 { -mag } else { mag }
}

/// Tanh-approximate GELU matching `crate::kernels::activation::gelu_tanh_scalar`.
#[inline]
pub(crate) fn gelu_tanh_scalar(g: f32) -> f32 {
    const K: f32 = 0.797_884_6_f32; // sqrt(2 / pi)
    let inner = K * (g + 0.044_715_f32 * g * g * g);
    0.5f32 * g * (1.0f32 + tanh_safe(inner))
}

/// Soft-clamped squared ReLU matching `crate::kernels::activation::relu_sqr_tanh_clamp_scalar`.
#[inline]
pub(crate) fn relu_sqr_tanh_clamp_scalar(x: f32, limit: f32) -> f32 {
    if x <= 0.0f32 {
        0.0f32
    } else {
        let c = if limit > 0.0f32 {
            limit * tanh_safe(x / limit)
        } else {
            x
        };
        c * c
    }
}

/// Map [`FfnActivation`] and its parameters to the canonical `(act_kind, p0, p1)` tuple.
#[allow(dead_code)]
#[inline]
pub fn moe_act_from_ffn(act: FfnActivation, p0: f32, p1: f32) -> (u32, f32, f32) {
    match act {
        FfnActivation::SwiGlu => (0, 0.0, 0.0),
        FfnActivation::SwiGluOai => (1, p0, p1),
        FfnActivation::SiTu => (2, p0, p1),
        FfnActivation::SwiGluClamped => (3, 0.0, p1),
        FfnActivation::ReluSqrClamped => (4, 0.0, p1),
        FfnActivation::GeGlu => (ACT_KIND_GEGLU, 0.0, 0.0),
    }
}

/// Apply MoE Stage-1 gated activation matching `crate::kernels::moe::moe_act_val`
/// plus [`ACT_KIND_GEGLU`] (`6`).
#[inline]
pub fn moe_act_apply(g: f32, u: f32, p0: f32, p1: f32, act_kind: u32) -> f32 {
    match act_kind {
        0 => (g / (1.0f32 + (-g).exp())) * u,
        1 => {
            let gc = g.min(p1);
            let uc = u.clamp(-p1, p1);
            let glu = gc / (1.0f32 + (-gc * p0).exp());
            (uc + 1.0f32) * glu
        }
        2 => {
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            let safe_p0 = p0.max(1.0e-6f32);
            let act = if p0 > 0.0f32 {
                p0 * tanh_safe(g / safe_p0)
            } else {
                g
            } * sig;
            let lin = if p1 > 0.0f32 {
                p1 * tanh_safe(u / p1)
            } else {
                u
            };
            act * lin
        }
        3 => {
            let gc = g.min(p1);
            let uc = u.clamp(-p1, p1);
            (gc / (1.0f32 + (-gc).exp())) * uc
        }
        4 => relu_sqr_tanh_clamp_scalar(u, p1),
        5 => {
            let sg = g / (1.0f32 + (-g).exp());
            let gc = if p1 > 0.0f32 { sg.min(p1) } else { sg };
            let uc = if p1 > 0.0f32 { u.clamp(-p1, p1) } else { u };
            gc * uc
        }
        ACT_KIND_GEGLU => gelu_tanh_scalar(g) * u,
        _ => 0.0,
    }
}

#[inline]
fn is_supported_ggml_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32
            | DType::F16
            | DType::BF16
            | DType::Q4_0
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::IQ3_XXS
            | DType::IQ4_NL
            | DType::IQ4_XS
            | DType::NVFP4
            | DType::MXFP4
            | DType::F8_E4M3
    )
}

/// Returns `true` if `proj` has a valid supported layout and sufficient backing bytes.
pub fn supports_proj(proj: &HostSpilledMoeProj) -> bool {
    let ne = proj.n_experts;
    let rows = proj.rows_per_expert;
    let cols = proj.cols;
    if ne == 0 || rows == 0 || cols == 0 {
        return false;
    }
    match proj.layout {
        HostMoeLayout::F32 => {
            let Some(req) = ne
                .checked_mul(rows)
                .and_then(|r| r.checked_mul(cols))
                .and_then(|e| e.checked_mul(4))
            else {
                return false;
            };
            !proj.planes.is_empty() && proj.planes[0].len() >= req
        }
        HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => {
            if !cols.is_multiple_of(32) || proj.planes.len() < 2 {
                return false;
            }
            let bpr = cols / 32;
            let qs_row_bytes = qs_row_stride_u32.saturating_mul(4);
            let sc_row_bytes = scales_per_row_u32.saturating_mul(4);
            if qs_row_bytes < cols || sc_row_bytes < bpr * 2 {
                return false;
            }
            let Some(total_rows) = ne.checked_mul(rows) else {
                return false;
            };
            let Some(req_qs) = total_rows.checked_mul(qs_row_bytes) else {
                return false;
            };
            let Some(req_sc) = total_rows.checked_mul(sc_row_bytes) else {
                return false;
            };
            proj.planes[0].len() >= req_qs && proj.planes[1].len() >= req_sc
        }
        HostMoeLayout::UProg24 => {
            if !cols.is_multiple_of(32) || proj.planes.len() < 3 {
                return false;
            }
            let bpr = cols / 32;
            let rq = rows.div_ceil(4);
            let padded = proj.padded_rows.max(rq * 4);
            let Some(bp_exp) = padded.checked_mul(bpr).and_then(|v| v.checked_mul(8)) else {
                return false;
            };
            let Some(sc_exp) = rq.checked_mul(bpr).and_then(|v| v.checked_mul(4)) else {
                return false;
            };
            proj.planes[0].len() / ne >= bp_exp
                && proj.planes[1].len() / ne >= bp_exp
                && proj.planes[2].len() / ne >= sc_exp
        }
        HostMoeLayout::U3Sliced => {
            if !cols.is_multiple_of(32) || proj.planes.len() < 3 {
                return false;
            }
            let bpr = cols / 32;
            let rq = rows.div_ceil(4);
            let Some(b2_exp) = rq.checked_mul(bpr).and_then(|v| v.checked_mul(32)) else {
                return false;
            };
            let b1_exp = b2_exp / 2;
            let sc_exp = b2_exp / 8;
            proj.planes[0].len() / ne >= b2_exp
                && proj.planes[1].len() / ne >= b1_exp
                && proj.planes[2].len() / ne >= sc_exp
        }
        HostMoeLayout::U2I8 => {
            if !cols.is_multiple_of(32) || proj.planes.len() < 2 {
                return false;
            }
            let bpr = cols / 32;
            let rq = rows.div_ceil(4);
            let Some(b2_exp) = rq.checked_mul(bpr).and_then(|v| v.checked_mul(32)) else {
                return false;
            };
            let sc_exp = b2_exp / 8;
            proj.planes[0].len() / ne >= b2_exp && proj.planes[1].len() / ne >= sc_exp
        }
        HostMoeLayout::GgmlRaw { dtype } => {
            if !is_supported_ggml_dtype(dtype) || proj.planes.is_empty() {
                return false;
            }
            let Ok(rb) = dtype.row_bytes(cols) else {
                return false;
            };
            let Some(req) = ne.checked_mul(rows).and_then(|r| r.checked_mul(rb)) else {
                return false;
            };
            proj.planes[0].len() >= req
        }
    }
}

/// Returns `true` if all three MoE projections are supported on the CPU SIMD path.
pub fn supports_trio(
    gate: &HostSpilledMoeProj,
    up: &HostSpilledMoeProj,
    down: &HostSpilledMoeProj,
) -> bool {
    supports_proj(gate) && supports_proj(up) && supports_proj(down)
}

#[inline]
fn read_u32_le(bytes: &[u8], byte_off: usize) -> u32 {
    let chunk: [u8; 4] = bytes[byte_off..byte_off + 4]
        .try_into()
        .expect("u32 slice in bounds");
    u32::from_le_bytes(chunk)
}

#[inline]
fn read_u16_le(bytes: &[u8], byte_off: usize) -> u16 {
    let chunk: [u8; 2] = bytes[byte_off..byte_off + 2]
        .try_into()
        .expect("u16 slice in bounds");
    u16::from_le_bytes(chunk)
}

#[inline]
fn read_f32_le(bytes: &[u8], byte_off: usize) -> f32 {
    let chunk: [u8; 4] = bytes[byte_off..byte_off + 4]
        .try_into()
        .expect("f32 slice in bounds");
    f32::from_le_bytes(chunk)
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED
            .get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// SIMD dot-product kernels (x86_64 AVX2+FMA + 8-wide portable fallback)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum, sum);
    let sum2 = _mm_add_ps(sum, shuf);
    _mm_cvtss_f32(_mm_add_ss(sum2, _mm_shuffle_ps::<0x55>(sum2, sum2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        unsafe {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), a0);
            a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(wp.add(i + 8)),
                _mm256_loadu_ps(xp.add(i + 8)),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(wp.add(i + 16)),
                _mm256_loadu_ps(xp.add(i + 16)),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(wp.add(i + 24)),
                _mm256_loadu_ps(xp.add(i + 24)),
                a3,
            );
        }
        i += 32;
    }
    while i + 8 <= n {
        unsafe {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), a0);
        }
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    while i < n {
        sum += read_f32_le(w_bytes, i * 4) * x[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_bytes_portable(w_bytes: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let mut acc = [0.0f32; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += read_f32_le(w_bytes, (i + j) * 4) * x[i + j];
        }
        i += 8;
    }
    let mut sum = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    while i < n {
        sum += read_f32_le(w_bytes, i * 4) * x[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_slice_portable(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len().min(x.len());
    let mut acc = [0.0f32; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += w[i + j] * x[i + j];
        }
        i += 8;
    }
    let mut sum = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    while i < n {
        sum += w[i] * x[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime checked AVX2 + FMA; `w_bytes` covers `x.len() * 4` bytes.
        return unsafe { dot_f32_bytes_avx2(w_bytes, x) };
    }
    dot_f32_bytes_portable(w_bytes, x)
}

#[inline]
fn dot_f32_slice(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len().min(x.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let wb = bytemuck::cast_slice(&w[..n]);
        // SAFETY: runtime checked AVX2 + FMA; `wb` has `n * 4` bytes matching `&x[..n]`.
        return unsafe { dot_f32_bytes_avx2(wb, &x[..n]) };
    }
    dot_f32_slice_portable(&w[..n], &x[..n])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_row_avx2(qs: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mut total = _mm256_setzero_ps();
    for b in 0..bpr {
        let d_bits = read_u16_le(scales, b * 2);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = qs.as_ptr().wrapping_add(b * 32);
        let x_ptr = x.as_ptr().wrapping_add(b * 32);
        let mut blk = _mm256_setzero_ps();
        for i in 0..4 {
            // SAFETY: caller verified `qs.len() >= bpr * 32` and `x.len() >= bpr * 32`.
            unsafe {
                let bytes = _mm_loadl_epi64(q_ptr.add(i * 8).cast());
                let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                let xv = _mm256_loadu_ps(x_ptr.add(i * 8));
                blk = _mm256_fmadd_ps(wf, xv, blk);
            }
        }
        total = _mm256_fmadd_ps(scale, blk, total);
    }
    hsum256_ps(total)
}

#[inline]
fn dot_q8_0_row_portable(qs: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mut total = 0.0f32;
    for b in 0..bpr {
        let d = f16::from_bits(read_u16_le(scales, b * 2)).to_f32();
        let q_off = b * 32;
        let x_off = b * 32;
        let mut acc = [0.0f32; 8];
        for chunk in 0..4 {
            let off = chunk * 8;
            for j in 0..8 {
                acc[j] += f32::from(qs[q_off + off + j] as i8) * x[x_off + off + j];
            }
        }
        let blk = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
        total += d * blk;
    }
    total
}

#[inline]
fn dot_q8_0_row(qs: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        // SAFETY: runtime checked AVX2 + FMA + F16C.
        return unsafe { dot_q8_0_row_avx2(qs, scales, x) };
    }
    dot_q8_0_row_portable(qs, scales, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_raw_row_avx2(raw: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mut total = _mm256_setzero_ps();
    for b in 0..bpr {
        let off = b * 34;
        let d_bits = read_u16_le(raw, off);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let x_ptr = x.as_ptr().wrapping_add(b * 32);
        let mut blk = _mm256_setzero_ps();
        for i in 0..4 {
            unsafe {
                let bytes = _mm_loadl_epi64(q_ptr.add(i * 8).cast());
                let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                let xv = _mm256_loadu_ps(x_ptr.add(i * 8));
                blk = _mm256_fmadd_ps(wf, xv, blk);
            }
        }
        total = _mm256_fmadd_ps(scale, blk, total);
    }
    hsum256_ps(total)
}

#[inline]
fn dot_q8_0_raw_row_portable(raw: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mut total = 0.0f32;
    for b in 0..bpr {
        let off = b * 34;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut acc = [0.0f32; 8];
        for chunk in 0..4 {
            let co = chunk * 8;
            for j in 0..8 {
                acc[j] += f32::from(raw[off + 2 + co + j] as i8) * x[x_off + co + j];
            }
        }
        let blk = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
        total += d * blk;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_0_raw_row_avx2(raw: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_ps(8.0f32);
    let mut total = 0.0f32;
    for b in 0..bpr {
        let off = b * 18;
        let d_bits = read_u16_le(raw, off);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let x_ptr = x.as_ptr().wrapping_add(b * 32);
        unsafe {
            let packed = _mm_loadu_si128(q_ptr.cast());
            let lo16 = _mm_and_si128(packed, mask_lo);
            let hi16 = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask_lo);
            let x0 = _mm256_loadu_ps(x_ptr);
            let x1 = _mm256_loadu_ps(x_ptr.add(8));
            let x2 = _mm256_loadu_ps(x_ptr.add(16));
            let x3 = _mm256_loadu_ps(x_ptr.add(24));
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo16)));
            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi16)));
            let mut dq = _mm256_mul_ps(w0, x0);
            dq = _mm256_fmadd_ps(w1, x1, dq);
            dq = _mm256_fmadd_ps(w2, x2, dq);
            dq = _mm256_fmadd_ps(w3, x3, dq);
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            total += d * hsum256_ps(_mm256_fnmadd_ps(eight, sx, dq));
        }
    }
    total
}

#[inline]
fn dot_q4_0_raw_row_portable(raw: &[u8], x: &[f32]) -> f32 {
    let bpr = x.len() / 32;
    let mut total = 0.0f32;
    for b in 0..bpr {
        let off = b * 18;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut dq = 0.0f32;
        let mut sx = 0.0f32;
        for i in 0..16 {
            let byte = raw[off + 2 + i];
            let lo = (byte & 0x0F) as f32;
            let hi = (byte >> 4) as f32;
            let xl = x[x_off + i];
            let xh = x[x_off + i + 16];
            dq += lo * xl + hi * xh;
            sx += xl + xh;
        }
        total += d * (dq - 8.0f32 * sx);
    }
    total
}

// ---------------------------------------------------------------------------
// Row-Quad rotated-domain kernels: UProg24, U3Sliced, U2I8
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_uprog24_rowquad_avx2(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let shifts_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [0.0f32; 4];

    for b in 0..bpr {
        let xp = x_rot.as_ptr().wrapping_add(b * 32);
        let (x0, x1, x2, x3, sum_x) = unsafe {
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            (x0, x1, x2, x3, hsum256_ps(sx))
        };
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = _mm256_set1_epi32(read_u32_le(hi_exp, off) as i32);
            let hi1 = _mm256_set1_epi32(read_u32_le(hi_exp, off + 4) as i32);
            let lo0 = _mm256_set1_epi32(read_u32_le(lo_exp, off) as i32);
            let lo1 = _mm256_set1_epi32(read_u32_le(lo_exp, off + 4) as i32);

            let q0 = _mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_lo), mask3),
            );
            let q1 = _mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_hi), mask3),
            );
            let q2 = _mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_lo), mask3),
            );
            let q3 = _mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_hi), mask3),
            );
            let mut dq = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), x0);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), x1, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), x2, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), x3, dq);
            acc[r] += scale * (hsum256_ps(dq) - 7.5f32 * sum_x);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_uprog24_rowquad_portable(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [0.0f32; 4];

    for b in 0..bpr {
        let xb = &x_rot[b * 32..(b + 1) * 32];
        let mut sx = 0.0f32;
        for &v in xb {
            sx += v;
        }
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = read_u32_le(hi_exp, off);
            let hi1 = read_u32_le(hi_exp, off + 4);
            let lo0 = read_u32_le(lo_exp, off);
            let lo1 = read_u32_le(lo_exp, off + 4);
            let mut dq = 0.0f32;
            for i in 0..16 {
                let s = i * 2;
                let q0 = (((hi0 >> s) & 3) << 2) | ((lo0 >> s) & 3);
                let q1 = (((hi1 >> s) & 3) << 2) | ((lo1 >> s) & 3);
                dq += (q0 as f32) * xb[i] + (q1 as f32) * xb[i + 16];
            }
            acc[r] += scale * (dq - 7.5f32 * sx);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_u3_sliced_rowquad_avx2(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let shifts2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let shifts1_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let shifts1_1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let shifts1_2 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let shifts1_3 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    let mask3 = _mm256_set1_epi32(3);
    let mask1 = _mm256_set1_epi32(1);
    let mut acc = [0.0f32; 4];

    for b in 0..bpr {
        let xp = x_rot.as_ptr().wrapping_add(b * 32);
        let (x0, x1, x2, x3, sum_x) = unsafe {
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            (x0, x1, x2, x3, hsum256_ps(sx))
        };
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let b1_base = blk_idx * 16;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + r * 4) as i32);
            let w2_1 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + 16 + r * 4) as i32);
            let w1 = _mm256_set1_epi32(read_u32_le(b1_exp, b1_base + r * 4) as i32);

            let q0 = _mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_0), mask1),
            );
            let q1 = _mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_1), mask1),
            );
            let q2 = _mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_2), mask1),
            );
            let q3 = _mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_3), mask1),
            );
            let mut dq = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), x0);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), x1, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), x2, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), x3, dq);
            acc[r] += scale * (hsum256_ps(dq) - 3.5f32 * sum_x);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_u3_sliced_rowquad_portable(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let mut acc = [0.0f32; 4];
    for b in 0..bpr {
        let xb = &x_rot[b * 32..(b + 1) * 32];
        let mut sx = 0.0f32;
        for &v in xb {
            sx += v;
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let b1_base = blk_idx * 16;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = read_u32_le(b2_exp, b2_base + r * 4);
            let w2_1 = read_u32_le(b2_exp, b2_base + 16 + r * 4);
            let w1 = read_u32_le(b1_exp, b1_base + r * 4);
            let mut dq = 0.0f32;
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = (((w2_0 >> s2) & 3) << 1) | ((w1 >> i) & 1);
                let u1 = (((w2_1 >> s2) & 3) << 1) | ((w1 >> (i + 16)) & 1);
                dq += (u0 as f32) * xb[i] + (u1 as f32) * xb[i + 16];
            }
            acc[r] += scale * (dq - 3.5f32 * sx);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_u2_i8_rowquad_avx2(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let shifts2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let mut acc = [0.0f32; 4];

    for b in 0..bpr {
        let xp = x_rot.as_ptr().wrapping_add(b * 32);
        let (x0, x1, x2, x3, sum_x) = unsafe {
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            (x0, x1, x2, x3, hsum256_ps(sx))
        };
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + r * 4) as i32);
            let w2_1 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + 16 + r * 4) as i32);
            let q0 = _mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_lo), mask3);
            let q1 = _mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_hi), mask3);
            let q2 = _mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_lo), mask3);
            let q3 = _mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_hi), mask3);
            let mut dq = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), x0);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), x1, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), x2, dq);
            dq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), x3, dq);
            acc[r] += scale * (hsum256_ps(dq) - 1.5f32 * sum_x);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

#[inline]
fn eval_u2_i8_rowquad_portable(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    let mut acc = [0.0f32; 4];
    for b in 0..bpr {
        let xb = &x_rot[b * 32..(b + 1) * 32];
        let mut sx = 0.0f32;
        for &v in xb {
            sx += v;
        }
        let blk_idx = rq * bpr + b;
        let b2_base = blk_idx * 32;
        let sc_base = blk_idx * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let w2_0 = read_u32_le(b2_exp, b2_base + r * 4);
            let w2_1 = read_u32_le(b2_exp, b2_base + 16 + r * 4);
            let mut dq = 0.0f32;
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = (w2_0 >> s2) & 3;
                let u1 = (w2_1 >> s2) & 3;
                dq += (u0 as f32) * xb[i] + (u1 as f32) * xb[i + 16];
            }
            acc[r] += scale * (dq - 1.5f32 * sx);
        }
    }
    out[..rows_valid].copy_from_slice(&acc[..rows_valid]);
}

// ---------------------------------------------------------------------------
// Expert matrix-vector dispatcher (parallelizes over rows / row-quads)
// ---------------------------------------------------------------------------

fn eval_expert_matvec(proj: &HostSpilledMoeProj, exp_id: usize, x: &[f32], out: &mut [f32]) {
    let ne = proj.n_experts.max(1);
    let e = exp_id.min(ne - 1);
    let rows = proj.rows_per_expert;
    let cols = proj.cols;
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);

    match proj.layout {
        HostMoeLayout::F32 => {
            let plane = &proj.planes[0];
            let exp_stride = plane.len() / ne;
            let row_bytes = cols * 4;
            let exp_slice = &plane[e * exp_stride..];
            out.par_iter_mut()
                .with_min_len(16)
                .enumerate()
                .for_each(|(r, dst)| {
                    let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                    *dst = dot_f32_bytes(row, x);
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
            out.par_iter_mut()
                .with_min_len(16)
                .enumerate()
                .for_each(|(r, dst)| {
                    let qs_row = &qs_exp[r * qs_row_bytes..r * qs_row_bytes + cols];
                    let sc_row = &sc_exp[r * sc_row_bytes..r * sc_row_bytes + (cols / 32) * 2];
                    *dst = dot_q8_0_row(qs_row, sc_row, x);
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
            let use_avx2 = has_avx2_fma();
            out.par_chunks_mut(4)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len();
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                        unsafe {
                            eval_uprog24_rowquad_avx2(
                                hi_exp, lo_exp, sc_exp, bpr, rq, valid, x, chunk,
                            );
                        }
                        return;
                    }
                    let _ = use_avx2;
                    eval_uprog24_rowquad_portable(hi_exp, lo_exp, sc_exp, bpr, rq, valid, x, chunk);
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
            out.par_chunks_mut(4)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len();
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                        unsafe {
                            eval_u3_sliced_rowquad_avx2(
                                b2_exp, b1_exp, sc_exp, bpr, rq, valid, x, chunk,
                            );
                        }
                        return;
                    }
                    let _ = use_avx2;
                    eval_u3_sliced_rowquad_portable(
                        b2_exp, b1_exp, sc_exp, bpr, rq, valid, x, chunk,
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
            out.par_chunks_mut(4)
                .with_min_len(4)
                .enumerate()
                .for_each(|(rq, chunk)| {
                    let valid = chunk.len();
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: runtime checked AVX2 + FMA; `supports_proj` validated bounds.
                        unsafe {
                            eval_u2_i8_rowquad_avx2(b2_exp, sc_exp, bpr, rq, valid, x, chunk);
                        }
                        return;
                    }
                    let _ = use_avx2;
                    eval_u2_i8_rowquad_portable(b2_exp, sc_exp, bpr, rq, valid, x, chunk);
                });
        }
        HostMoeLayout::GgmlRaw { dtype } => {
            let plane = &proj.planes[0];
            let exp_stride = plane.len() / ne;
            let row_bytes = dtype.row_bytes(cols).expect("validated dtype row_bytes");
            let exp_slice = &plane[e * exp_stride..];
            match dtype {
                DType::F32 => {
                    out.par_iter_mut()
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            *dst = dot_f32_bytes(row, x);
                        });
                }
                DType::Q8_0 => {
                    out.par_iter_mut()
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            #[cfg(target_arch = "x86_64")]
                            if has_avx2_fma_f16c() {
                                // SAFETY: runtime checked AVX2 + FMA + F16C.
                                *dst = unsafe { dot_q8_0_raw_row_avx2(row, x) };
                                return;
                            }
                            *dst = dot_q8_0_raw_row_portable(row, x);
                        });
                }
                DType::Q4_0 => {
                    out.par_iter_mut()
                        .with_min_len(16)
                        .enumerate()
                        .for_each(|(r, dst)| {
                            let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                            #[cfg(target_arch = "x86_64")]
                            if has_avx2_fma_f16c() {
                                // SAFETY: runtime checked AVX2 + FMA + F16C.
                                *dst = unsafe { dot_q4_0_raw_row_avx2(row, x) };
                                return;
                            }
                            *dst = dot_q4_0_raw_row_portable(row, x);
                        });
                }
                _ => {
                    out.par_iter_mut()
                        .with_min_len(8)
                        .enumerate()
                        .for_each_init(
                            || vec![0.0f32; cols],
                            |tmp, (r, dst)| {
                                let row = &exp_slice[r * row_bytes..(r + 1) * row_bytes];
                                if dequantize_row(dtype, row, tmp).is_ok() {
                                    *dst = dot_f32_slice(tmp, x);
                                } else {
                                    *dst = 0.0;
                                }
                            },
                        );
                }
            }
        }
    }
}

/// Evaluate a host-spilled MoE layer directly in host RAM using Rayon + SIMD.
///
/// Parallelizes across all active `(token, expert_slot)` pairs (and across rows
/// inside each expert when `d_ff` / `in_dim` are large enough to saturate cores).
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
    {
        return None;
    }
    if x.len() < batch * in_dim || top_idx.len() < batch * k || top_w.len() < batch * k {
        return None;
    }

    let stage1_needs_fwht = gate.layout.expects_fwht_input() || up.layout.expects_fwht_input();
    let down_needs_fwht = down.layout.expects_fwht_input();
    let x_rot = if stage1_needs_fwht {
        let mut r = x[..batch * in_dim].to_vec();
        fwht_blocks32(&mut r).ok()?;
        Some(r)
    } else {
        None
    };

    let n_experts = gate.n_experts.max(up.n_experts).max(down.n_experts);
    let n_slots = batch * k;
    let slot_outputs: Vec<Vec<f32>> = (0..n_slots)
        .into_par_iter()
        .map(|slot_global| {
            let t = slot_global / k;
            let w = top_w[slot_global];
            let mut slot_out = vec![0.0f32; in_dim];
            if w == 0.0f32 {
                return slot_out;
            }
            let exp_id = (top_idx[slot_global] as usize).min(n_experts - 1);
            let x_raw_t = &x[t * in_dim..(t + 1) * in_dim];
            let x_rot_t = x_rot.as_ref().map(|r| &r[t * in_dim..(t + 1) * in_dim]);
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

    // Deterministic accumulation order across slots.
    let mut out = vec![0.0f32; batch * in_dim];
    for t in 0..batch {
        let dst = &mut out[t * in_dim..(t + 1) * in_dim];
        for s in 0..k {
            let src = &slot_outputs[t * k + s];
            for c in 0..in_dim {
                dst[c] += src[c];
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::quant::{
        dequantize_q4_0_row, dequantize_q4_k_row, quantize_q4_0_row, quantize_q4_k_row,
        quantize_q8_0_row,
    };
    use crate::core::repack::repack_q8_0_multi_bytes;
    use crate::core::rowquad::{
        dequantize_u2_i8_row, dequantize_u3_sliced_row, dequantize_uprog24_row, quantize_u2_i8,
        quantize_u3_sliced, quantize_uprog24,
    };

    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.0 >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
            u * scale * 2.0
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scalar_moe_ref(
        gate_deq: &[f32],
        up_deq: &[f32],
        down_deq: &[f32],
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
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * in_dim];
        for t in 0..batch {
            let xt = &x[t * in_dim..(t + 1) * in_dim];
            for s in 0..k {
                let e = top_idx[t * k + s] as usize;
                let w = top_w[t * k + s];
                let mut act = vec![0.0f32; d_ff];
                for j in 0..d_ff {
                    let g_row = &gate_deq[(e * d_ff + j) * in_dim..][..in_dim];
                    let u_row = &up_deq[(e * d_ff + j) * in_dim..][..in_dim];
                    let g: f32 = g_row.iter().zip(xt).map(|(a, b)| a * b).sum();
                    let u: f32 = u_row.iter().zip(xt).map(|(a, b)| a * b).sum();
                    act[j] = moe_act_apply(g, u, p0, p1, act_kind);
                }
                for c in 0..in_dim {
                    let d_row = &down_deq[(e * in_dim + c) * d_ff..][..d_ff];
                    let y: f32 = d_row.iter().zip(&act).map(|(a, b)| a * b).sum();
                    out[t * in_dim + c] += w * y;
                }
            }
        }
        out
    }

    fn make_f32_proj(src: &[f32], n_exp: usize, rows: usize, cols: usize) -> HostSpilledMoeProj {
        HostSpilledMoeProj {
            layout: HostMoeLayout::F32,
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: rows,
            planes: vec![bytemuck::cast_slice(src).to_vec()],
        }
    }

    fn make_q8_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let total_rows = n_exp * rows;
        let mut raw_q8 = Vec::new();
        let mut deq = vec![0.0f32; total_rows * cols];
        for r in 0..total_rows {
            let enc = quantize_q8_0_row(&src[r * cols..(r + 1) * cols]).unwrap();
            crate::core::quant::dequantize_q8_0_row(&enc, &mut deq[r * cols..(r + 1) * cols])
                .unwrap();
            raw_q8.extend_from_slice(&enc);
        }
        let rep = repack_q8_0_multi_bytes(&[(&raw_q8, total_rows)], cols, false).unwrap();
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::Q8_0SoA {
                qs_row_stride_u32: rep.qs_row_stride_u32,
                scales_per_row_u32: rep.scales_per_row_u32,
            },
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: rows,
            planes: vec![rep.qs, rep.scales],
        };
        (proj, deq)
    }

    fn make_uprog_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        let mut deq = vec![0.0f32; n_exp * rows * cols];
        for e in 0..n_exp {
            let rep =
                quantize_uprog24(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols).unwrap();
            padded = rep.padded_rows;
            for r in 0..rows {
                dequantize_uprog24_row(
                    &rep,
                    r,
                    &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::UProg24,
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: padded,
            planes: vec![
                bytemuck::cast_slice(&phi).to_vec(),
                bytemuck::cast_slice(&plo).to_vec(),
                bytemuck::cast_slice(&psc).to_vec(),
            ],
        };
        (proj, deq)
    }

    fn make_u3_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let mut pb2 = Vec::new();
        let mut pb1 = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        let mut deq = vec![0.0f32; n_exp * rows * cols];
        for e in 0..n_exp {
            let rep = quantize_u3_sliced(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols)
                .unwrap();
            padded = rep.padded_rows;
            for r in 0..rows {
                dequantize_u3_sliced_row(
                    &rep,
                    r,
                    &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            pb2.extend_from_slice(&rep.plane_b2);
            pb1.extend_from_slice(&rep.plane_b1);
            psc.extend_from_slice(&rep.scales);
        }
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::U3Sliced,
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: padded,
            planes: vec![
                bytemuck::cast_slice(&pb2).to_vec(),
                bytemuck::cast_slice(&pb1).to_vec(),
                bytemuck::cast_slice(&psc).to_vec(),
            ],
        };
        (proj, deq)
    }

    fn make_u2_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let mut pb2 = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        let mut deq = vec![0.0f32; n_exp * rows * cols];
        for e in 0..n_exp {
            let rep =
                quantize_u2_i8(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols).unwrap();
            padded = rep.padded_rows;
            for r in 0..rows {
                dequantize_u2_i8_row(
                    &rep,
                    r,
                    &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
                )
                .unwrap();
            }
            pb2.extend_from_slice(&rep.plane_b2);
            psc.extend_from_slice(&rep.scales);
        }
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::U2I8,
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: padded,
            planes: vec![
                bytemuck::cast_slice(&pb2).to_vec(),
                bytemuck::cast_slice(&psc).to_vec(),
            ],
        };
        (proj, deq)
    }

    fn make_q4_0_raw_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let total_rows = n_exp * rows;
        let mut raw = Vec::new();
        let mut deq = vec![0.0f32; total_rows * cols];
        for r in 0..total_rows {
            let enc = quantize_q4_0_row(&src[r * cols..(r + 1) * cols]).unwrap();
            dequantize_q4_0_row(&enc, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&enc);
        }
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::GgmlRaw { dtype: DType::Q4_0 },
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: rows,
            planes: vec![raw],
        };
        (proj, deq)
    }

    fn make_q4_k_raw_proj(
        src: &[f32],
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> (HostSpilledMoeProj, Vec<f32>) {
        let total_rows = n_exp * rows;
        let mut raw = Vec::new();
        let mut deq = vec![0.0f32; total_rows * cols];
        for r in 0..total_rows {
            let enc = quantize_q4_k_row(&src[r * cols..(r + 1) * cols]).unwrap();
            dequantize_q4_k_row(&enc, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&enc);
        }
        let proj = HostSpilledMoeProj {
            layout: HostMoeLayout::GgmlRaw { dtype: DType::Q4_K },
            n_experts: n_exp,
            rows_per_expert: rows,
            cols,
            padded_rows: rows,
            planes: vec![raw],
        };
        (proj, deq)
    }

    #[test]
    fn hybrid_cpu_moe_env_policy() {
        assert!(!should_use_hybrid_cpu_moe_for(true, None));
        assert!(should_use_hybrid_cpu_moe_for(false, None));
        assert!(should_use_hybrid_cpu_moe_for(true, Some("1")));
        assert!(!should_use_hybrid_cpu_moe_for(false, Some("0")));
    }

    #[test]
    fn cpu_moe_simd_parity_all_variants() {
        let (n_exp, in_dim, d_ff, k) = (6usize, 256usize, 256usize, 2usize);
        let mut rng = Lcg::new(20261230);
        let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.15);
        let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.15);
        let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.15);

        let f32_trio = (
            make_f32_proj(&gate_f32, n_exp, d_ff, in_dim),
            make_f32_proj(&up_f32, n_exp, d_ff, in_dim),
            make_f32_proj(&down_f32, n_exp, in_dim, d_ff),
        );
        let (q8_g, q8_gd) = make_q8_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (q8_u, q8_ud) = make_q8_proj(&up_f32, n_exp, d_ff, in_dim);
        let (q8_d, q8_dd) = make_q8_proj(&down_f32, n_exp, in_dim, d_ff);
        let (up24_g, up24_gd) = make_uprog_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (up24_u, up24_ud) = make_uprog_proj(&up_f32, n_exp, d_ff, in_dim);
        let (up24_d, up24_dd) = make_uprog_proj(&down_f32, n_exp, in_dim, d_ff);
        let (u3_g, u3_gd) = make_u3_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (u3_u, u3_ud) = make_u3_proj(&up_f32, n_exp, d_ff, in_dim);
        let (u3_d, u3_dd) = make_u3_proj(&down_f32, n_exp, in_dim, d_ff);
        let (u2_g, u2_gd) = make_u2_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (u2_u, u2_ud) = make_u2_proj(&up_f32, n_exp, d_ff, in_dim);
        let (u2_d, u2_dd) = make_u2_proj(&down_f32, n_exp, in_dim, d_ff);
        let (q4_g, q4_gd) = make_q4_0_raw_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (q4_u, q4_ud) = make_q4_0_raw_proj(&up_f32, n_exp, d_ff, in_dim);
        let (q4_d, q4_dd) = make_q4_0_raw_proj(&down_f32, n_exp, in_dim, d_ff);
        let (q4k_g, q4k_gd) = make_q4_k_raw_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (q4k_u, q4k_ud) = make_q4_k_raw_proj(&up_f32, n_exp, d_ff, in_dim);
        let (q4k_d, q4k_dd) = make_q4_k_raw_proj(&down_f32, n_exp, in_dim, d_ff);

        let variants: Vec<(
            &str,
            &HostSpilledMoeProj,
            &HostSpilledMoeProj,
            &HostSpilledMoeProj,
            &[f32],
            &[f32],
            &[f32],
            f32,
        )> = vec![
            (
                "F32",
                &f32_trio.0,
                &f32_trio.1,
                &f32_trio.2,
                &gate_f32,
                &up_f32,
                &down_f32,
                1e-4,
            ),
            ("Q8_0SoA", &q8_g, &q8_u, &q8_d, &q8_gd, &q8_ud, &q8_dd, 1e-2),
            (
                "UProg24", &up24_g, &up24_u, &up24_d, &up24_gd, &up24_ud, &up24_dd, 1e-2,
            ),
            (
                "U3Sliced", &u3_g, &u3_u, &u3_d, &u3_gd, &u3_ud, &u3_dd, 1e-2,
            ),
            ("U2I8", &u2_g, &u2_u, &u2_d, &u2_gd, &u2_ud, &u2_dd, 1e-2),
            (
                "GgmlRaw_Q4_0",
                &q4_g,
                &q4_u,
                &q4_d,
                &q4_gd,
                &q4_ud,
                &q4_dd,
                1e-2,
            ),
            (
                "GgmlRaw_Q4_K",
                &q4k_g,
                &q4k_u,
                &q4k_d,
                &q4k_gd,
                &q4k_ud,
                &q4k_dd,
                1e-2,
            ),
        ];

        for batch in [1usize, 4usize] {
            let x = rng.vec(batch * in_dim, 0.25);
            let mut top_idx = Vec::with_capacity(batch * k);
            let mut top_w = Vec::with_capacity(batch * k);
            for t in 0..batch {
                top_idx.push(((t * 2 + 1) % n_exp) as u32);
                top_idx.push(((t * 2 + 4) % n_exp) as u32);
                top_w.push(0.65);
                top_w.push(0.35);
            }
            for (name, g, u, d, gd, ud, dd, tol) in &variants {
                let got = try_eval_host_spilled_moe_cpu(
                    g, u, d, &x, &top_idx, &top_w, batch, in_dim, d_ff, k, 0, 0.0, 0.0,
                )
                .unwrap_or_else(|| panic!("{name} returned None"));
                let expected = scalar_moe_ref(
                    gd, ud, dd, &x, &top_idx, &top_w, batch, in_dim, d_ff, k, 0, 0.0, 0.0,
                );
                let max_err = got
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < *tol,
                    "{name} batch={batch} max_abs_err={max_err} >= {tol}"
                );
            }
        }

        // Verify all activation kinds on F32.
        let x = rng.vec(in_dim, 0.35);
        let top_idx = [1u32, 3u32];
        let top_w = [0.6f32, 0.4f32];
        let acts: &[(u32, f32, f32)] = &[
            (0, 0.0, 0.0),
            (1, 1.702, 7.0),
            (2, 2.0, 4.0),
            (3, 0.0, 5.0),
            (4, 0.0, 6.0),
            (5, 0.0, 4.0),
            (ACT_KIND_GEGLU, 0.0, 0.0),
        ];
        for &(act_kind, p0, p1) in acts {
            let got = try_eval_host_spilled_moe_cpu(
                &f32_trio.0,
                &f32_trio.1,
                &f32_trio.2,
                &x,
                &top_idx,
                &top_w,
                1,
                in_dim,
                d_ff,
                k,
                act_kind,
                p0,
                p1,
            )
            .unwrap();
            let expected = scalar_moe_ref(
                &gate_f32, &up_f32, &down_f32, &x, &top_idx, &top_w, 1, in_dim, d_ff, k, act_kind,
                p0, p1,
            );
            let max_err = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "act_kind={act_kind} max_abs_err={max_err}");
        }
    }

    #[test]
    fn bench_hybrid_cpu_moe_vs_pcie_staging() {
        let (n_exp, in_dim, d_ff, k) = (8usize, 512usize, 512usize, 2usize);
        let iters = 5usize;
        let mut rng = Lcg::new(42);
        let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
        let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
        let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.08);
        let x = rng.vec(in_dim, 0.2);
        let top_idx = [1u32, 5u32];
        let top_w = [0.6f32, 0.4f32];

        let (q8_g, _) = make_q8_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (q8_u, _) = make_q8_proj(&up_f32, n_exp, d_ff, in_dim);
        let (q8_d, _) = make_q8_proj(&down_f32, n_exp, in_dim, d_ff);
        let (up24_g, _) = make_uprog_proj(&gate_f32, n_exp, d_ff, in_dim);
        let (up24_u, _) = make_uprog_proj(&up_f32, n_exp, d_ff, in_dim);
        let (up24_d, _) = make_uprog_proj(&down_f32, n_exp, in_dim, d_ff);

        for (label, g, u, d) in [
            ("Q8_0SoA", &q8_g, &q8_u, &q8_d),
            ("UProg24", &up24_g, &up24_u, &up24_d),
        ] {
            let active_bytes = ((g.host_bytes() + u.host_bytes() + d.host_bytes()) as f64)
                * (k as f64 / n_exp as f64);
            let t0 = std::time::Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..iters {
                let out = try_eval_host_spilled_moe_cpu(
                    g, u, d, &x, &top_idx, &top_w, 1, in_dim, d_ff, k, 0, 0.0, 0.0,
                )
                .unwrap();
                acc += out[0];
            }
            let ms = (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64);
            let eff_gbs = (active_bytes / 1e9) / (ms / 1e3);
            let pcie_gen4_ms = (active_bytes / 16e9) * 1e3;
            println!(
                "hybrid_cpu_moe [{label}] active={:.2} MiB | cpu={ms:.3} ms ({eff_gbs:.1} GB/s) | pcie4_16GBs_floor={pcie_gen4_ms:.3} ms | chk={acc:.4}",
                active_bytes / (1024.0 * 1024.0),
            );
        }
    }
}
