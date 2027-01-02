//! Apple Silicon (`metal-native`) kernel suite and hardware dispatch policies.
//!
//! Covers M1–M4 Base/Pro/Max, M3/M4/M5 Ultra (`192–512 GiB`, `64 MiB` SLC), and
//! M5/M6+ Metal 4 (`cooperative_tensor` / GPU Neural Accelerators) while strictly
//! enforcing Apple Silicon's `32 KiB` threadgroup memory ceiling and UMA working-set
//! safety invariants.

pub mod batched_gemv;
pub mod cmma8_prefill;
pub mod fused_ops;
pub mod gemv;
pub mod kv_attn;
pub mod policy;

#[cfg(test)]
mod tests;

pub use batched_gemv::{
    try_gemm_rq_metal_batched, try_gemm_uprog24_metal_batched, try_gemm_uspq3_ldlq_metal_batched,
};
pub use cmma8_prefill::{
    METAL_CMMA8_64X8_BK32_4SG_SHMEM_BYTES, METAL_CMMA8_64X16_BK32_4SG_SHMEM_BYTES,
    METAL_CMMA8_64X64_BK32_4SG_SHMEM_BYTES, METAL_CMMA8_64X64_BK64_4SG_SHMEM_BYTES,
    launch_rq_cmma8_64x8_4sg_bk32, launch_rq_cmma8_64x16_4sg_bk32, launch_rq_cmma8_64x64_bk64,
    launch_uprog24_cmma8_64x8_4sg_bk32, launch_uprog24_cmma8_64x16_4sg_bk32,
    launch_uprog24_cmma8_64x64_bk64,
};
pub use fused_ops::{
    metal_argmax_f32_vec4, metal_fused_add_rms_norm_fwht_vec4, metal_fused_add_rms_norm_vec4,
    metal_rms_norm_q8_1_vec4, metal_rms_norm_rope_inplace, metal_rms_norm_vec4,
};
pub use gemv::{
    MetalMlpAct, try_gemv_q4k_gate_up_act_metal, try_gemv_q4k_metal_rowpair,
    try_gemv_q6k_metal_rowpair, try_gemv_u3_sliced_metal, try_gemv_uprog24_gate_up_act_metal,
    try_gemv_uprog24_metal_u4_f4, try_gemv_uprog45_gate_up_act_metal, try_gemv_uprog45_metal,
    try_gemv_uprog46_gate_up_act_metal, try_gemv_uprog46_metal, try_gemv_uspq3_gate_up_act_metal,
    try_gemv_uspq3_ldlq_metal,
};
pub use kv_attn::{
    METAL_KV_ROT_PREFILL_CMMA8_HD256_SHMEM_BYTES, METAL_KV_ROT_PREFILL_CMMA8_HD512_SHMEM_BYTES,
    METAL_KV_ROT_PREFILL_CMMA8_SHMEM_BYTES, select_metal_kv_gqa_group,
    try_flash_attention_kv_rot_metal_decode, try_flash_attention_kv_rot_metal_prefill,
};
pub use policy::{
    METAL_MAX_THREADGROUP_BYTES, MetalConcurrentDecision, MetalConcurrentPolicy, MetalHardwareTier,
    MetalMppCapabilities, MetalPrefillTile, metal_gemv_cdim_for_tier, parse_apple_m_generation,
    select_metal_prefill_tile,
};
