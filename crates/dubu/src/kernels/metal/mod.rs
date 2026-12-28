//! Apple Silicon (`metal-native`) kernel suite and hardware dispatch policies.
//!
//! Covers M1–M4 Base/Pro/Max, M3/M4/M5 Ultra (`192–512 GiB`, `64 MiB` SLC), and
//! M5/M6+ Metal 4 (`cooperative_tensor` / GPU Neural Accelerators) while strictly
//! enforcing Apple Silicon's `32 KiB` threadgroup memory ceiling and UMA working-set
//! safety invariants.

pub mod cmma8_prefill;
pub mod fused_ops;
pub mod gemv;
pub mod policy;

#[cfg(test)]
mod tests;

pub use cmma8_prefill::launch_uprog24_cmma8_64x64_bk64;
pub use fused_ops::{metal_fused_add_rms_norm_vec4, metal_rms_norm_q8_1_vec4, metal_rms_norm_vec4};
pub use gemv::{
    try_gemv_q4k_metal_rowpair, try_gemv_q6k_metal_rowpair, try_gemv_uprog24_metal_u4_f4,
};
pub use policy::{
    METAL_MAX_THREADGROUP_BYTES, MetalConcurrentDecision, MetalConcurrentPolicy, MetalHardwareTier,
    MetalPrefillTile, metal_gemv_cdim_for_tier, select_metal_prefill_tile,
};
