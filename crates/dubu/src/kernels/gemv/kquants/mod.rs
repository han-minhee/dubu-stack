use crate::kernels::backend::Device;

mod metal_rpp1;
mod q4k;
mod q4k_direct;
mod q4k_fused;
mod q5k;
mod q6k;

/// Tuned 1D GEMV workgroup size for K-quant DP4A / FP32 decode kernels.
/// On Intel Xe (`Panther Lake` Xe3, `Lunar Lake` Xe2, `Arc B580/B570/A770`), caps warps-per-WG
/// at `wpg = 4` (`128` on SIMD32, `64` on SIMD16) unless overridden by `DUBU_GEMV_WPG` to
/// maximize workgroup concurrency across Xe cores without register throttling.
#[inline]
pub(super) fn kquant_gemv_cube_dim(dev: &Device, rows: usize) -> u32 {
    if dev.profile.family == crate::core::TargetFamily::IntelGpu {
        let plane_dim = dev.profile.plane_dim.max(1);
        let wpg = crate::kernels::tunables::gemv_wpg_override().unwrap_or(4);
        (plane_dim * wpg).clamp(plane_dim, 256)
    } else {
        dev.profile.preferred_gemv_cube_dim(rows)
    }
}

pub use q4k::gemv_q4k_soa;
pub use q4k::gemv_q4k_soa_dual;
pub use q4k::gemv_q4k_soa_row_pair;
pub(crate) use q4k::q4k_two_row_one_tok_vec4;
pub use q4k_direct::gemv_q4k_direct;
pub use q4k_direct::gemv_q4k_direct_q8_1_b1;
pub use q4k_direct::gemv_q4k_direct_q8_1_sums_b1;
pub use q4k_fused::gemv_q4k_soa_gate_up_geglu;
pub use q4k_fused::gemv_q4k_soa_gate_up_geglu_b1;
pub use q4k_fused::gemv_q4k_soa_gate_up_swiglu;
pub use q4k_fused::gemv_q4k_soa_gate_up_swiglu_b1;
pub use q4k_fused::gemv_q4k_soa_q8_1_b1;
pub use q4k_fused::gemv_q4k_soa_q8_1_gate_up_geglu_b1;
pub use q5k::gemv_q5k_soa;
pub use q5k::gemv_q5k_soa_q8_1_b1;
pub use q5k::gemv_q5k_soa_q8_1_sums_b1;
pub use q6k::gemv_q6k_soa;
pub use q6k::gemv_q6k_soa_q8_1_b1;
