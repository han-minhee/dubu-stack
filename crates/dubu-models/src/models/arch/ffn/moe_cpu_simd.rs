//! Rayon-parallel, SIMD-vectorized CPU MoE expert evaluation directly over
//! [`HostSpilledMoeProj`] host RAM backing slices.
//!
//! Eliminates PCIe H2D expert weight staging for cold/spilled MoE experts on
//! discrete GPUs during decode and low-batch inference. Only the small
//! `[batch, in_dim]` activations and `[batch, k]` routing tensors cross PCIe.

use crate::models::arch::packed_moe::{HostMoeLayout, HostSpilledMoeProj};
use crate::models::config::FfnActivation;
use dubu_core::core::DType;
use dubu_core::core::quant::dequantize_row;
use dubu_core::core::rowquad::{fwht_blocks32, ue5m3_to_f32};
use dubu_core::plan::bounds::{ExpertComputeDecision, decide_uncached_expert_compute};
use dubu_kernels::kernels::Device;
use half::f16;
use rayon::prelude::*;
use std::collections::BTreeMap;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `act_kind` tag for GeGLU (matching `moe/mod.rs` slots `0..=5` without collision).
pub const ACT_KIND_GEGLU: u32 = 6;

/// Runtime-detected CPU SIMD tier used by the host MoE kernels.
pub fn detected_cpu_isa() -> &'static str {
    if has_avx512f() {
        "avx512f"
    } else if has_avx2_fma_f16c() {
        "avx2+fma+f16c"
    } else if has_avx2_fma() {
        "avx2+fma"
    } else if has_neon_dotprod() {
        "neon+dotprod"
    } else if has_neon() {
        "neon"
    } else {
        "portable"
    }
}

/// Pure decision helper for hybrid CPU MoE dispatch.
#[allow(dead_code)]
#[inline]
pub fn should_use_hybrid_cpu_moe_for(unified_memory: bool, env_val: Option<&str>) -> bool {
    match env_val {
        Some("0") => false,
        Some("1") => true,
        _ => !unified_memory,
    }
}

/// Pure decision helper for roofline-gated hybrid CPU MoE dispatch.
///
/// - `DUBU_HYBRID_CPU_MOE=0` -> `false`
/// - `DUBU_HYBRID_CPU_MOE=1` -> `true`
/// - `DUBU_HYBRID_CPU_MOE=auto` -> consult [`decide_uncached_expert_compute`]
///   on discrete GPUs (returns `false` on UMA or when `active_experts == 0`)
/// - Default (unset) -> `!unified_memory`
#[inline]
pub fn should_use_hybrid_cpu_moe_rooflined_for(
    unified_memory: bool,
    gpu_bw_gbs: f64,
    gpu_tflops_fp16: f64,
    batch: usize,
    active_experts: usize,
    isa: &str,
    env_val: Option<&str>,
) -> bool {
    match env_val {
        Some("0") => false,
        Some("1") => true,
        Some("auto") => {
            if unified_memory || active_experts == 0 {
                return false;
            }
            // Representative Q4-class MoE expert (matches `plan/tests.rs` Table 9 baseline).
            const EXPERT_PARAMS: u64 = 3 * 7168 * 2048;
            const EXPERT_BYTES: u64 = (EXPERT_PARAMS as f64 * 0.5625) as u64;
            const CPU_BW_BPS: f64 = 72.0e9;
            let cpu_flops = match isa {
                "avx512f" => 6.0e12,
                "avx2+fma+f16c" | "avx2+fma" | "neon+dotprod" => 3.0e12,
                _ => 1.0e12,
            };
            let gpu_bw = gpu_bw_gbs.max(1.0) * 1.0e9;
            let gpu_flops = gpu_tflops_fp16.max(0.1) * 1.0e12;
            let link_bw = if gpu_bw >= 1200.0e9 {
                52.0e9 // PCIe Gen5 x16 effective
            } else {
                24.0e9 // PCIe Gen4 x16 effective
            };
            let b = batch.max(1).min(u32::MAX as usize) as u32;
            matches!(
                decide_uncached_expert_compute(
                    b,
                    EXPERT_PARAMS,
                    EXPERT_BYTES,
                    CPU_BW_BPS,
                    cpu_flops,
                    gpu_bw,
                    gpu_flops,
                    link_bw,
                    15.0,
                    1,
                ),
                ExpertComputeDecision::RunOnCpu { .. }
            )
        }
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
#[allow(dead_code)]
pub fn should_use_hybrid_cpu_moe(dev: &Device) -> bool {
    let env_val = std::env::var("DUBU_HYBRID_CPU_MOE").ok();
    should_use_hybrid_cpu_moe_for(dev.profile.unified_memory, env_val.as_deref())
}

/// Roofline-gated variant of [`should_use_hybrid_cpu_moe`].
///
/// - `DUBU_HYBRID_CPU_MOE=0` forces GPU staging.
/// - `DUBU_HYBRID_CPU_MOE=1` forces hybrid CPU MoE.
/// - `DUBU_HYBRID_CPU_MOE=auto` consults [`decide_uncached_expert_compute`] using
///   `dev.profile.effective_bandwidth_gbs()`, `dev.profile.effective_tflops_fp16()`,
///   a PCIe link estimate, and `batch`.
/// - Default (unset): `!dev.profile.unified_memory`.
pub fn should_use_hybrid_cpu_moe_rooflined(
    dev: &Device,
    batch: usize,
    active_experts: usize,
) -> bool {
    let env_val = std::env::var("DUBU_HYBRID_CPU_MOE").ok();
    should_use_hybrid_cpu_moe_rooflined_for(
        dev.profile.unified_memory,
        dev.profile.effective_bandwidth_gbs(),
        dev.profile.effective_tflops_fp16(),
        batch,
        active_experts,
        detected_cpu_isa(),
        env_val.as_deref(),
    )
}

/// Overflow-safe `tanh(x)` matching `dubu_kernels::kernels::activation::tanh_safe`.
#[inline]
pub fn tanh_safe(x: f32) -> f32 {
    let ax = x.abs();
    let e = (-2.0f32 * ax).exp();
    let mag = (1.0f32 - e) / (1.0f32 + e);
    if x < 0.0f32 { -mag } else { mag }
}

/// Tanh-approximate GELU matching `dubu_kernels::kernels::activation::gelu_tanh_scalar`.
#[inline]
pub fn gelu_tanh_scalar(g: f32) -> f32 {
    const K: f32 = 0.797_884_6_f32; // sqrt(2 / pi)
    let inner = K * (g + 0.044_715_f32 * g * g * g);
    0.5f32 * g * (1.0f32 + tanh_safe(inner))
}

/// Soft-clamped squared ReLU matching `dubu_kernels::kernels::activation::relu_sqr_tanh_clamp_scalar`.
#[inline]
pub fn relu_sqr_tanh_clamp_scalar(x: f32, limit: f32) -> f32 {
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

/// Apply MoE Stage-1 gated activation matching `dubu_kernels::kernels::moe::moe_act_val`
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
fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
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

#[inline]
fn has_neon_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod")
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[inline]
fn has_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// SIMD dot-product kernels: AVX-512F, AVX2+FMA(+F16C), NEON(+DotProd), portable
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[inline]
fn quantize_x_q8_block32(x: &[f32], q_out: &mut Vec<i8>, sc_out: &mut Vec<f32>) {
    let bpr = x.len() / 32;
    q_out.resize(bpr * 32, 0);
    sc_out.resize(bpr, 0.0);
    for b in 0..bpr {
        let xb = &x[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let qb = &mut q_out[b * 32..(b + 1) * 32];
        if max_abs == 0.0f32 {
            sc_out[b] = 0.0;
            qb.fill(0);
        } else {
            sc_out[b] = max_abs / 127.0f32;
            let inv = 127.0f32 / max_abs;
            for i in 0..32 {
                qb[i] = (xb[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_row_mtok_avx512f<const M: usize>(
    w_bytes: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [_mm512_setzero_ps(); M];
    let mut a1 = [_mm512_setzero_ps(); M];
    let mut i = 0usize;
    while i + 32 <= n {
        let (w0, w1) = unsafe { (_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(wp.add(i + 16))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(xp.add(i + 16))) };
            a0[j] = _mm512_fmadd_ps(w0, x0, a0[j]);
            a1[j] = _mm512_fmadd_ps(w1, x1, a1[j]);
        }
        i += 32;
    }
    while i + 16 <= n {
        let w0 = unsafe { _mm512_loadu_ps(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(i)) };
            a0[j] = _mm512_fmadd_ps(w0, x0, a0[j]);
        }
        i += 16;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = _mm512_reduce_add_ps(_mm512_add_ps(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_row_4tok_avx512f(w_bytes: &[u8], xs: &[&[f32]; 4], out: &mut [f32]) {
    unsafe { dot_f32_row_mtok_avx512f::<4>(w_bytes, xs, out) };
}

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
unsafe fn dot_f32_row_mtok_avx2<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [_mm256_setzero_ps(); M];
    let mut a1 = [_mm256_setzero_ps(); M];
    let mut i = 0usize;
    while i + 16 <= n {
        let (w0, w1) = unsafe { (_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(wp.add(i + 8))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(xp.add(i + 8))) };
            a0[j] = _mm256_fmadd_ps(w0, x0, a0[j]);
            a1[j] = _mm256_fmadd_ps(w1, x1, a1[j]);
        }
        i += 16;
    }
    while i + 8 <= n {
        let w0 = unsafe { _mm256_loadu_ps(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(i)) };
            a0[j] = _mm256_fmadd_ps(w0, x0, a0[j]);
        }
        i += 8;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = hsum256_ps(_mm256_add_ps(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_row_mtok_neon<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let n = xs[0].len();
    let wp = w_bytes.as_ptr().cast::<f32>();
    let mut a0 = [vdupq_n_f32(0.0); M];
    let mut a1 = [vdupq_n_f32(0.0); M];
    let mut i = 0usize;
    while i + 8 <= n {
        let (w0, w1) = unsafe { (vld1q_f32(wp.add(i)), vld1q_f32(wp.add(i + 4))) };
        for j in 0..M {
            let xp = xs[j].as_ptr();
            let (x0, x1) = unsafe { (vld1q_f32(xp.add(i)), vld1q_f32(xp.add(i + 4))) };
            a0[j] = vfmaq_f32(a0[j], w0, x0);
            a1[j] = vfmaq_f32(a1[j], w1, x1);
        }
        i += 8;
    }
    while i + 4 <= n {
        let w0 = unsafe { vld1q_f32(wp.add(i)) };
        for j in 0..M {
            let x0 = unsafe { vld1q_f32(xs[j].as_ptr().add(i)) };
            a0[j] = vfmaq_f32(a0[j], w0, x0);
        }
        i += 4;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        sum[j] = vaddvq_f32(vaddq_f32(a0[j], a1[j]));
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[inline]
fn dot_f32_row_mtok_portable<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let n = xs[0].len();
    let mut acc = [[0.0f32; 8]; M];
    let mut i = 0usize;
    while i + 8 <= n {
        for lane in 0..8 {
            let wv = read_f32_le(w_bytes, (i + lane) * 4);
            for j in 0..M {
                acc[j][lane] += wv * xs[j][i + lane];
            }
        }
        i += 8;
    }
    let mut sum = [0.0f32; M];
    for j in 0..M {
        let a = &acc[j];
        sum[j] = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
    }
    while i < n {
        let wv = read_f32_le(w_bytes, i * 4);
        for j in 0..M {
            sum[j] += wv * xs[j][i];
        }
        i += 1;
    }
    out[..M].copy_from_slice(&sum);
}

#[inline]
fn dot_f32_row_mtok<const M: usize>(w_bytes: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            if M == 4
                && let Ok(xs4) = xs.as_slice().try_into()
            {
                // SAFETY: runtime checked AVX-512F; `w_bytes` covers `xs[0].len() * 4` bytes.
                unsafe { dot_f32_row_4tok_avx512f(w_bytes, xs4, out) };
                return;
            }
            // SAFETY: runtime checked AVX-512F; `w_bytes` covers `xs[0].len() * 4` bytes.
            unsafe { dot_f32_row_mtok_avx512f::<M>(w_bytes, xs, out) };
            return;
        }
        if has_avx2_fma() {
            // SAFETY: runtime checked AVX2 + FMA; `w_bytes` covers `xs[0].len() * 4` bytes.
            unsafe { dot_f32_row_mtok_avx2::<M>(w_bytes, xs, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: runtime checked NEON; `w_bytes` covers `xs[0].len() * 4` bytes.
        unsafe { dot_f32_row_mtok_neon::<M>(w_bytes, xs, out) };
        return;
    }
    dot_f32_row_mtok_portable::<M>(w_bytes, xs, out);
}

#[allow(dead_code)]
#[inline]
fn dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let mut out = [0.0f32; 1];
    dot_f32_row_mtok::<1>(w_bytes, &[x], &mut out);
    out[0]
}

#[inline]
fn dot_f32_slice_mtok<const M: usize>(w: &[f32], xs: &[&[f32]; M], out: &mut [f32]) {
    let mut n = w.len();
    for x in xs {
        n = n.min(x.len());
    }
    let xs_n: [&[f32]; M] = std::array::from_fn(|j| &xs[j][..n]);
    let wb: &[u8] = bytemuck::cast_slice(&w[..n]);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            // SAFETY: runtime checked AVX-512F; `wb` has `n * 4` bytes matching `xs_n`.
            unsafe { dot_f32_row_mtok_avx512f::<M>(wb, &xs_n, out) };
            return;
        }
        if has_avx2_fma() {
            // SAFETY: runtime checked AVX2 + FMA; `wb` has `n * 4` bytes matching `xs_n`.
            unsafe { dot_f32_row_mtok_avx2::<M>(wb, &xs_n, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: runtime checked NEON; `wb` has `n * 4` bytes matching `xs_n`.
        unsafe { dot_f32_row_mtok_neon::<M>(wb, &xs_n, out) };
        return;
    }
    dot_f32_row_mtok_portable::<M>(wb, &xs_n, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q8_0_row_mtok_avx512f<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm512_setzero_ps(); M];
    for b in 0..bpr {
        // Scalar f16 decode avoids requiring `f16c`, `avx512bw`, or `avx512vl`.
        let scale = _mm512_set1_ps(f16::from_bits(read_u16_le(scales, b * 2)).to_f32());
        let q_ptr = qs.as_ptr().wrapping_add(b * 32);
        let mut blk = [_mm512_setzero_ps(); M];
        for i in 0..2 {
            let bytes = unsafe { _mm_loadu_si128(q_ptr.add(i * 16).cast()) };
            let wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 16)) };
                blk[j] = _mm512_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm512_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = _mm512_reduce_add_ps(total[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_row_mtok_avx2<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm256_setzero_ps(); M];
    for b in 0..bpr {
        let d_bits = read_u16_le(scales, b * 2);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = qs.as_ptr().wrapping_add(b * 32);
        let mut blk = [_mm256_setzero_ps(); M];
        for i in 0..4 {
            let bytes = unsafe { _mm_loadl_epi64(q_ptr.add(i * 8).cast()) };
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 8)) };
                blk[j] = _mm256_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm256_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = hsum256_ps(total[j]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_row_mtok_neon_dotprod<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xqs: &[&[i8]; M],
    xscs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xqs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let d = f16::from_bits(read_u16_le(scales, b * 2)).to_f32();
        let q_ptr = qs.as_ptr().wrapping_add(b * 32).cast::<i8>();
        let (w0, w1) = unsafe { (vld1q_s8(q_ptr), vld1q_s8(q_ptr.add(16))) };
        for j in 0..M {
            let x_ptr = xqs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1) = unsafe { (vld1q_s8(x_ptr), vld1q_s8(x_ptr.add(16))) };
            let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            total[j] += (d * xscs[j][b]) * (vaddvq_s32(acc) as f32);
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_row_mtok_neon<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [vdupq_n_f32(0.0); M];
    for b in 0..bpr {
        let dv = vdupq_n_f32(f16::from_bits(read_u16_le(scales, b * 2)).to_f32());
        let q_ptr = qs.as_ptr().wrapping_add(b * 32).cast::<i8>();
        let mut blk = [vdupq_n_f32(0.0); M];
        for i in 0..4 {
            let q8 = unsafe { vld1_s8(q_ptr.add(i * 8)) };
            let q16 = vmovl_s8(q8);
            let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            let wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            for j in 0..M {
                let xp = xs[j].as_ptr().wrapping_add(b * 32 + i * 8);
                let (x0, x1) = unsafe { (vld1q_f32(xp), vld1q_f32(xp.add(4))) };
                blk[j] = vfmaq_f32(blk[j], wf0, x0);
                blk[j] = vfmaq_f32(blk[j], wf1, x1);
            }
        }
        for j in 0..M {
            total[j] = vfmaq_f32(total[j], dv, blk[j]);
        }
    }
    for j in 0..M {
        out[j] = vaddvq_f32(total[j]);
    }
}

#[inline]
fn dot_q8_0_row_mtok_portable<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let d = f16::from_bits(read_u16_le(scales, b * 2)).to_f32();
        let off_base = b * 32;
        let mut acc = [[0.0f32; 8]; M];
        for chunk in 0..4 {
            let off = off_base + chunk * 8;
            for lane in 0..8 {
                let wv = f32::from(qs[off + lane] as i8);
                for j in 0..M {
                    acc[j][lane] += wv * xs[j][off + lane];
                }
            }
        }
        for j in 0..M {
            let a = &acc[j];
            let blk = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
            total[j] += d * blk;
        }
    }
    out[..M].copy_from_slice(&total);
}

#[inline]
fn dot_q8_0_row_mtok<const M: usize>(
    qs: &[u8],
    scales: &[u8],
    xs: &[&[f32]; M],
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] x_q8: Option<(
        &[&[i8]; M],
        &[&[f32]; M],
    )>,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512f() {
            // SAFETY: runtime checked AVX-512F.
            unsafe { dot_q8_0_row_mtok_avx512f::<M>(qs, scales, xs, out) };
            return;
        }
        if has_avx2_fma_f16c() {
            // SAFETY: runtime checked AVX2 + FMA + F16C.
            unsafe { dot_q8_0_row_mtok_avx2::<M>(qs, scales, xs, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_dotprod()
            && let Some((xqs, xscs)) = x_q8
        {
            // SAFETY: runtime checked NEON + DotProd.
            unsafe { dot_q8_0_row_mtok_neon_dotprod::<M>(qs, scales, xqs, xscs, out) };
            return;
        }
        if has_neon() {
            // SAFETY: runtime checked NEON.
            unsafe { dot_q8_0_row_mtok_neon::<M>(qs, scales, xs, out) };
            return;
        }
    }
    dot_q8_0_row_mtok_portable::<M>(qs, scales, xs, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_q8_0_raw_row_mtok_avx512f<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm512_setzero_ps(); M];
    for b in 0..bpr {
        let off = b * 34;
        let scale = _mm512_set1_ps(f16::from_bits(read_u16_le(raw, off)).to_f32());
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let mut blk = [_mm512_setzero_ps(); M];
        for i in 0..2 {
            let bytes = unsafe { _mm_loadu_si128(q_ptr.add(i * 16).cast()) };
            let wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm512_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 16)) };
                blk[j] = _mm512_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm512_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = _mm512_reduce_add_ps(total[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_raw_row_mtok_avx2<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [_mm256_setzero_ps(); M];
    for b in 0..bpr {
        let off = b * 34;
        let d_bits = read_u16_le(raw, off);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let mut blk = [_mm256_setzero_ps(); M];
        for i in 0..4 {
            let bytes = unsafe { _mm_loadl_epi64(q_ptr.add(i * 8).cast()) };
            let wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            for j in 0..M {
                let xv = unsafe { _mm256_loadu_ps(xs[j].as_ptr().add(b * 32 + i * 8)) };
                blk[j] = _mm256_fmadd_ps(wf, xv, blk[j]);
            }
        }
        for j in 0..M {
            total[j] = _mm256_fmadd_ps(scale, blk[j], total[j]);
        }
    }
    for j in 0..M {
        out[j] = hsum256_ps(total[j]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_raw_row_mtok_neon_dotprod<const M: usize>(
    raw: &[u8],
    xqs: &[&[i8]; M],
    xscs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xqs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 34;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let q_ptr = raw.as_ptr().wrapping_add(off + 2).cast::<i8>();
        let (w0, w1) = unsafe { (vld1q_s8(q_ptr), vld1q_s8(q_ptr.add(16))) };
        for j in 0..M {
            let x_ptr = xqs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1) = unsafe { (vld1q_s8(x_ptr), vld1q_s8(x_ptr.add(16))) };
            let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
            total[j] += (d * xscs[j][b]) * (vaddvq_s32(acc) as f32);
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q8_0_raw_row_mtok_neon<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mut total = [vdupq_n_f32(0.0); M];
    for b in 0..bpr {
        let off = b * 34;
        let dv = vdupq_n_f32(f16::from_bits(read_u16_le(raw, off)).to_f32());
        let q_ptr = raw.as_ptr().wrapping_add(off + 2).cast::<i8>();
        let mut blk = [vdupq_n_f32(0.0); M];
        for i in 0..4 {
            let q8 = unsafe { vld1_s8(q_ptr.add(i * 8)) };
            let q16 = vmovl_s8(q8);
            let wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            let wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            for j in 0..M {
                let xp = xs[j].as_ptr().wrapping_add(b * 32 + i * 8);
                let (x0, x1) = unsafe { (vld1q_f32(xp), vld1q_f32(xp.add(4))) };
                blk[j] = vfmaq_f32(blk[j], wf0, x0);
                blk[j] = vfmaq_f32(blk[j], wf1, x1);
            }
        }
        for j in 0..M {
            total[j] = vfmaq_f32(total[j], dv, blk[j]);
        }
    }
    for j in 0..M {
        out[j] = vaddvq_f32(total[j]);
    }
}

#[inline]
fn dot_q8_0_raw_row_mtok_portable<const M: usize>(raw: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 34;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut acc = [[0.0f32; 8]; M];
        for chunk in 0..4 {
            let co = chunk * 8;
            for lane in 0..8 {
                let wv = f32::from(raw[off + 2 + co + lane] as i8);
                for j in 0..M {
                    acc[j][lane] += wv * xs[j][x_off + co + lane];
                }
            }
        }
        for j in 0..M {
            let a = &acc[j];
            let blk = (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7]);
            total[j] += d * blk;
        }
    }
    out[..M].copy_from_slice(&total);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_0_raw_row_mtok_avx2<const M: usize>(
    raw: &[u8],
    xs: &[&[f32]; M],
    out: &mut [f32],
) {
    let bpr = xs[0].len() / 32;
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_ps(8.0f32);
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 18;
        let d_bits = read_u16_le(raw, off);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d_bits))));
        let q_ptr = raw.as_ptr().wrapping_add(off + 2);
        let packed = unsafe { _mm_loadu_si128(q_ptr.cast()) };
        let lo16 = _mm_and_si128(packed, mask_lo);
        let hi16 = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask_lo);
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo16)));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi16)));
        for j in 0..M {
            let xp = xs[j].as_ptr().wrapping_add(b * 32);
            let (x0, x1, x2, x3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            let mut dq = _mm256_mul_ps(w0, x0);
            dq = _mm256_fmadd_ps(w1, x1, dq);
            dq = _mm256_fmadd_ps(w2, x2, dq);
            dq = _mm256_fmadd_ps(w3, x3, dq);
            let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            total[j] += d * hsum256_ps(_mm256_fnmadd_ps(eight, sx, dq));
        }
    }
    out[..M].copy_from_slice(&total);
}

#[inline]
fn dot_q4_0_raw_row_mtok_portable<const M: usize>(raw: &[u8], xs: &[&[f32]; M], out: &mut [f32]) {
    let bpr = xs[0].len() / 32;
    let mut total = [0.0f32; M];
    for b in 0..bpr {
        let off = b * 18;
        let d = f16::from_bits(read_u16_le(raw, off)).to_f32();
        let x_off = b * 32;
        let mut dq = [0.0f32; M];
        let mut sx = [0.0f32; M];
        for i in 0..16 {
            let byte = raw[off + 2 + i];
            let lo = (byte & 0x0F) as f32;
            let hi = (byte >> 4) as f32;
            for j in 0..M {
                let xl = xs[j][x_off + i];
                let xh = xs[j][x_off + i + 16];
                dq[j] += lo * xl + hi * xh;
                sx[j] += xl + xh;
            }
        }
        for j in 0..M {
            total[j] += d * (dq[j] - 8.0f32 * sx[j]);
        }
    }
    out[..M].copy_from_slice(&total);
}

// ---------------------------------------------------------------------------
// Row-Quad rotated-domain kernels: UProg24, U3Sliced, U2I8 (single & M-token)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_uprog24_rowquad_mtok_avx512f<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm512_set1_epi32(3);
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm512_setzero_ps(); M];
        let mut x1 = [_mm512_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1) = unsafe { (_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16))) };
            x0[j] = v0;
            x1[j] = v1;
            sum_x[j] = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
        }
        let sc_base = (rq * bpr + b) * 4;
        for r in 0..rows_valid {
            let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
            if scale == 0.0f32 {
                continue;
            }
            let off = (row0 + r) * row_stride + b * 8;
            let hi0 = _mm512_set1_epi32(read_u32_le(hi_exp, off) as i32);
            let hi1 = _mm512_set1_epi32(read_u32_le(hi_exp, off + 4) as i32);
            let lo0 = _mm512_set1_epi32(read_u32_le(lo_exp, off) as i32);
            let lo1 = _mm512_set1_epi32(read_u32_le(lo_exp, off + 4) as i32);

            let q0 = _mm512_or_si512(
                _mm512_slli_epi32::<2>(_mm512_and_si512(_mm512_srlv_epi32(hi0, shifts), mask3)),
                _mm512_and_si512(_mm512_srlv_epi32(lo0, shifts), mask3),
            );
            let q1 = _mm512_or_si512(
                _mm512_slli_epi32::<2>(_mm512_and_si512(_mm512_srlv_epi32(hi1, shifts), mask3)),
                _mm512_and_si512(_mm512_srlv_epi32(lo1, shifts), mask3),
            );
            let w0 = _mm512_cvtepi32_ps(q0);
            let w1 = _mm512_cvtepi32_ps(q1);
            for j in 0..M {
                let dq = _mm512_fmadd_ps(w1, x1[j], _mm512_mul_ps(w0, x0[j]));
                acc[r][j] += scale * (_mm512_reduce_add_ps(dq) - 7.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_uprog24_rowquad_mtok_avx2<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
        }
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

            let w0 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_lo), mask3),
            ));
            let w1 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi0, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo0, shifts_hi), mask3),
            ));
            let w2 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_lo), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_lo), mask3),
            ));
            let w3 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<2>(_mm256_and_si256(_mm256_srlv_epi32(hi1, shifts_hi), mask3)),
                _mm256_and_si256(_mm256_srlv_epi32(lo1, shifts_hi), mask3),
            ));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(w0, x0[j]);
                dq = _mm256_fmadd_ps(w1, x1[j], dq);
                dq = _mm256_fmadd_ps(w2, x2[j], dq);
                dq = _mm256_fmadd_ps(w3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 7.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_uprog24_rowquad_mtok_neon<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    // SAFETY: Baseline ARMv8-A NEON intrinsics are always available on aarch64.
    unsafe {
        let neg_shifts = vld1q_s32([0i32, -2, -4, -6].as_ptr());
        let mask3 = vdupq_n_u32(3);
        let row0 = rq * 4;
        let row_stride = bpr * 8;
        let mut acc = [[0.0f32; M]; 4];

        for b in 0..bpr {
            let mut x_vecs = [[vdupq_n_f32(0.0); 8]; M];
            let mut sum_x = [0.0f32; M];
            for j in 0..M {
                let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
                let mut sx = vdupq_n_f32(0.0);
                for k in 0..8 {
                    let v = vld1q_f32(xp.add(k * 4));
                    x_vecs[j][k] = v;
                    sx = vaddq_f32(sx, v);
                }
                sum_x[j] = vaddvq_f32(sx);
            }
            let sc_base = (rq * bpr + b) * 4;
            for r in 0..rows_valid {
                let scale = ue5m3_to_f32(sc_exp[sc_base + r]);
                if scale == 0.0f32 {
                    continue;
                }
                let off = (row0 + r) * row_stride + b * 8;
                let mut w_vecs = [vdupq_n_f32(0.0); 8];
                for k in 0..8 {
                    let hi = vdupq_n_u32(hi_exp[off + k] as u32);
                    let lo = vdupq_n_u32(lo_exp[off + k] as u32);
                    let q_hi = vandq_u32(vshlq_u32(hi, neg_shifts), mask3);
                    let q_lo = vandq_u32(vshlq_u32(lo, neg_shifts), mask3);
                    w_vecs[k] = vcvtq_f32_u32(vorrq_u32(vshlq_n_u32::<2>(q_hi), q_lo));
                }
                for j in 0..M {
                    let mut dq0 = vdupq_n_f32(0.0);
                    let mut dq1 = vdupq_n_f32(0.0);
                    for k in 0..4 {
                        dq0 = vfmaq_f32(dq0, w_vecs[k], x_vecs[j][k]);
                        dq1 = vfmaq_f32(dq1, w_vecs[k + 4], x_vecs[j][k + 4]);
                    }
                    acc[r][j] += scale * (vaddvq_f32(vaddq_f32(dq0, dq1)) - 7.5f32 * sum_x[j]);
                }
            }
        }
        for r in 0..rows_valid {
            out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
        }
    }
}

#[inline]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn eval_uprog24_rowquad_mtok_portable<const M: usize>(
    hi_exp: &[u8],
    lo_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let row0 = rq * 4;
    let row_stride = bpr * 8;
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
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
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s = i * 2;
                let q0 = ((((hi0 >> s) & 3) << 2) | ((lo0 >> s) & 3)) as f32;
                let q1 = ((((hi1 >> s) & 3) << 2) | ((lo1 >> s) & 3)) as f32;
                for j in 0..M {
                    dq[j] += q0 * xs_rot[j][off_x + i] + q1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 7.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_u3_sliced_rowquad_mtok_avx2<const M: usize>(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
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
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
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
            let w2_0 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + r * 4) as i32);
            let w2_1 = _mm256_set1_epi32(read_u32_le(b2_exp, b2_base + 16 + r * 4) as i32);
            let w1 = _mm256_set1_epi32(read_u32_le(b1_exp, b1_base + r * 4) as i32);

            let q0 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_0), mask1),
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_0, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_1), mask1),
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_lo),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_2), mask1),
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_or_si256(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srlv_epi32(w2_1, shifts2_hi),
                    mask3,
                )),
                _mm256_and_si256(_mm256_srlv_epi32(w1, shifts1_3), mask1),
            ));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(q0, x0[j]);
                dq = _mm256_fmadd_ps(q1, x1[j], dq);
                dq = _mm256_fmadd_ps(q2, x2[j], dq);
                dq = _mm256_fmadd_ps(q3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 3.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_u3_sliced_rowquad_mtok_portable<const M: usize>(
    b2_exp: &[u8],
    b1_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let mut acc = [[0.0f32; M]; 4];
    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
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
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = ((((w2_0 >> s2) & 3) << 1) | ((w1 >> i) & 1)) as f32;
                let u1 = ((((w2_1 >> s2) & 3) << 1) | ((w1 >> (i + 16)) & 1)) as f32;
                for j in 0..M {
                    dq[j] += u0 * xs_rot[j][off_x + i] + u1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 3.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_u2_i8_rowquad_mtok_avx2<const M: usize>(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let shifts2_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let shifts2_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    let mask3 = _mm256_set1_epi32(3);
    let mut acc = [[0.0f32; M]; 4];

    for b in 0..bpr {
        let mut x0 = [_mm256_setzero_ps(); M];
        let mut x1 = [_mm256_setzero_ps(); M];
        let mut x2 = [_mm256_setzero_ps(); M];
        let mut x3 = [_mm256_setzero_ps(); M];
        let mut sum_x = [0.0f32; M];
        for j in 0..M {
            let xp = xs_rot[j].as_ptr().wrapping_add(b * 32);
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            x0[j] = v0;
            x1[j] = v1;
            x2[j] = v2;
            x3[j] = v3;
            let sx = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            sum_x[j] = hsum256_ps(sx);
        }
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
            let q0 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_lo), mask3));
            let q1 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_0, shifts2_hi), mask3));
            let q2 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_lo), mask3));
            let q3 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(w2_1, shifts2_hi), mask3));
            for j in 0..M {
                let mut dq = _mm256_mul_ps(q0, x0[j]);
                dq = _mm256_fmadd_ps(q1, x1[j], dq);
                dq = _mm256_fmadd_ps(q2, x2[j], dq);
                dq = _mm256_fmadd_ps(q3, x3[j], dq);
                acc[r][j] += scale * (hsum256_ps(dq) - 1.5f32 * sum_x[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_u2_i8_rowquad_mtok_portable<const M: usize>(
    b2_exp: &[u8],
    sc_exp: &[u8],
    bpr: usize,
    rq: usize,
    rows_valid: usize,
    xs_rot: &[&[f32]; M],
    out: &mut [f32],
) {
    let mut acc = [[0.0f32; M]; 4];
    for b in 0..bpr {
        let off_x = b * 32;
        let mut sx = [0.0f32; M];
        for j in 0..M {
            let mut s = 0.0f32;
            for &v in &xs_rot[j][off_x..off_x + 32] {
                s += v;
            }
            sx[j] = s;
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
            let mut dq = [0.0f32; M];
            for i in 0..16 {
                let s2 = i * 2;
                let u0 = ((w2_0 >> s2) & 3) as f32;
                let u1 = ((w2_1 >> s2) & 3) as f32;
                for j in 0..M {
                    dq[j] += u0 * xs_rot[j][off_x + i] + u1 * xs_rot[j][off_x + i + 16];
                }
            }
            for j in 0..M {
                acc[r][j] += scale * (dq[j] - 1.5f32 * sx[j]);
            }
        }
    }
    for r in 0..rows_valid {
        out[r * M..(r + 1) * M].copy_from_slice(&acc[r]);
    }
}

// ---------------------------------------------------------------------------
// Expert matrix-vector dispatchers (single-token & grouped M-token in 1..=4)
// ---------------------------------------------------------------------------

fn eval_expert_matvec_mtok<const M: usize>(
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
fn eval_expert_matvec(proj: &HostSpilledMoeProj, exp_id: usize, x: &[f32], out: &mut [f32]) {
    eval_expert_matvec_mtok::<1>(proj, exp_id, &[x], out);
}

#[allow(clippy::too_many_arguments)]
fn eval_expert_chunk_mtok<const M: usize>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::quant::{
        dequantize_q4_0_row, dequantize_q4_k_row, quantize_q4_0_row, quantize_q4_k_row,
        quantize_q8_0_row,
    };
    use dubu_core::core::repack::repack_q8_0_multi_bytes;
    use dubu_core::core::rowquad::{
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
            dubu_core::core::quant::dequantize_q8_0_row(&enc, &mut deq[r * cols..(r + 1) * cols])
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

        // Roofline-gated auto mode: UMA stays on GPU; discrete RTX 5090 class
        // picks CPU for low batch (B=1, B=16) and flips to GPU for huge batch.
        assert!(!should_use_hybrid_cpu_moe_rooflined_for(
            true,
            215.0,
            59.0,
            1,
            2,
            "avx512f",
            Some("auto")
        ));
        assert!(should_use_hybrid_cpu_moe_rooflined_for(
            false,
            1790.0,
            290.0,
            1,
            2,
            "avx512f",
            Some("auto")
        ));
        assert!(should_use_hybrid_cpu_moe_rooflined_for(
            false,
            1790.0,
            290.0,
            16,
            2,
            "avx512f",
            Some("auto")
        ));
        assert!(!should_use_hybrid_cpu_moe_rooflined_for(
            false,
            1790.0,
            290.0,
            64,
            2,
            "avx512f",
            Some("auto")
        ));
        assert!(should_use_hybrid_cpu_moe_rooflined_for(
            true,
            215.0,
            59.0,
            64,
            2,
            "avx512f",
            Some("1")
        ));
        assert!(!should_use_hybrid_cpu_moe_rooflined_for(
            false,
            1790.0,
            290.0,
            1,
            2,
            "avx512f",
            Some("0")
        ));
        assert!(should_use_hybrid_cpu_moe_rooflined_for(
            false, 1790.0, 290.0, 64, 2, "avx512f", None
        ));
        assert!(!should_use_hybrid_cpu_moe_rooflined_for(
            true, 215.0, 59.0, 1, 2, "avx512f", None
        ));
        assert!(matches!(
            detected_cpu_isa(),
            "avx512f" | "avx2+fma+f16c" | "avx2+fma" | "neon+dotprod" | "neon" | "portable"
        ));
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

        type TrioVariant<'a> = (
            &'a str,
            &'a HostSpilledMoeProj,
            &'a HostSpilledMoeProj,
            &'a HostSpilledMoeProj,
            &'a [f32],
            &'a [f32],
            &'a [f32],
            f32,
        );
        let variants: Vec<TrioVariant<'_>> = vec![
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

        for batch in [1usize, 4usize, 16usize] {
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
        let isa = detected_cpu_isa();
        let mut rng = Lcg::new(42);
        let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
        let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
        let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.08);
        let x1 = rng.vec(in_dim, 0.2);
        let top_idx1 = [1u32, 5u32];
        let top_w1 = [0.6f32, 0.4f32];

        let batch_p = 16usize;
        let x16 = rng.vec(batch_p * in_dim, 0.2);
        let mut top_idx16 = Vec::with_capacity(batch_p * k);
        let mut top_w16 = Vec::with_capacity(batch_p * k);
        let mut exp_counts = vec![0usize; n_exp];
        for t in 0..batch_p {
            let e0 = t % n_exp;
            let e1 = (t + 3) % n_exp;
            top_idx16.push(e0 as u32);
            top_idx16.push(e1 as u32);
            exp_counts[e0] += 1;
            exp_counts[e1] += 1;
            top_w16.push(0.6);
            top_w16.push(0.4);
        }
        let chunk_loads_16: usize = exp_counts.iter().map(|c| c.div_ceil(4)).sum();
        let reuse_16 = (batch_p * k) as f64 / chunk_loads_16.max(1) as f64;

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
            let bytes_per_exp =
                ((g.host_bytes() + u.host_bytes() + d.host_bytes()) as f64) / (n_exp as f64);
            let active_bytes_1 = bytes_per_exp * (k as f64);
            let t0 = std::time::Instant::now();
            let mut acc1 = 0.0f32;
            for _ in 0..iters {
                let out = try_eval_host_spilled_moe_cpu(
                    g, u, d, &x1, &top_idx1, &top_w1, 1, in_dim, d_ff, k, 0, 0.0, 0.0,
                )
                .unwrap();
                acc1 += out[0];
            }
            let ms1 = (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64);
            let gbs1 = (active_bytes_1 / 1e9) / (ms1 / 1e3);
            let pcie4_ms1 = (active_bytes_1 / 16e9) * 1e3;

            let dram_bytes_16 = bytes_per_exp * (chunk_loads_16 as f64);
            let logical_bytes_16 = bytes_per_exp * ((batch_p * k) as f64);
            let t1 = std::time::Instant::now();
            let mut acc16 = 0.0f32;
            for _ in 0..iters {
                let out = try_eval_host_spilled_moe_cpu(
                    g, u, d, &x16, &top_idx16, &top_w16, batch_p, in_dim, d_ff, k, 0, 0.0, 0.0,
                )
                .unwrap();
                acc16 += out[0];
            }
            let ms16 = (t1.elapsed().as_secs_f64() * 1e3) / (iters as f64);
            let dram_gbs16 = (dram_bytes_16 / 1e9) / (ms16 / 1e3);
            let eff_gbs16 = (logical_bytes_16 / 1e9) / (ms16 / 1e3);
            println!(
                "hybrid_cpu_moe [{label}] isa={isa} | B=1 active={:.2} MiB cpu={ms1:.3} ms ({gbs1:.1} GB/s, pcie4={pcie4_ms1:.3} ms) | B=16 grouped cpu={ms16:.3} ms (dram={dram_gbs16:.1} GB/s, eff={eff_gbs16:.1} GB/s, reuse={reuse_16:.2}x) | chk={acc1:.4}/{acc16:.4}",
                active_bytes_1 / (1024.0 * 1024.0),
            );
        }
    }
}
