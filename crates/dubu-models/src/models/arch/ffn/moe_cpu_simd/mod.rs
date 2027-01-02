//! Rayon-parallel, SIMD-vectorized CPU MoE expert evaluation directly over
//! [`HostSpilledMoeProj`] host RAM backing slices.
//!
//! Eliminates PCIe H2D expert weight staging for cold/spilled MoE experts on
//! discrete GPUs during decode and low-batch inference. Only the small
//! `[batch, in_dim]` activations and `[batch, k]` routing tensors cross PCIe.

mod dispatch;
mod quant_dot;
mod uprog;

#[cfg(test)]
mod tests;

pub use dispatch::try_eval_host_spilled_moe_cpu;

use crate::models::arch::packed_moe::{HostMoeLayout, HostSpilledMoeProj};
use crate::models::config::FfnActivation;
use dubu_core::core::DType;
use dubu_core::plan::bounds::{ExpertComputeDecision, decide_uncached_expert_compute};
use dubu_kernels::kernels::Device;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::OnceLock;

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
pub(super) fn is_supported_ggml_dtype(dtype: DType) -> bool {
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
pub(super) fn read_u32_le(bytes: &[u8], byte_off: usize) -> u32 {
    let chunk: [u8; 4] = bytes[byte_off..byte_off + 4]
        .try_into()
        .expect("u32 slice in bounds");
    u32::from_le_bytes(chunk)
}

#[inline]
pub(super) fn read_u16_le(bytes: &[u8], byte_off: usize) -> u16 {
    let chunk: [u8; 2] = bytes[byte_off..byte_off + 2]
        .try_into()
        .expect("u16 slice in bounds");
    u16::from_le_bytes(chunk)
}

#[inline]
pub(super) fn read_f32_le(bytes: &[u8], byte_off: usize) -> f32 {
    let chunk: [u8; 4] = bytes[byte_off..byte_off + 4]
        .try_into()
        .expect("f32 slice in bounds");
    f32::from_le_bytes(chunk)
}

#[inline]
pub(super) fn has_avx512f() -> bool {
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
pub(super) fn has_avx2_fma() -> bool {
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
pub(super) fn has_avx2_fma_f16c() -> bool {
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
pub(super) fn has_neon_dotprod() -> bool {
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
pub(super) fn has_neon() -> bool {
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
