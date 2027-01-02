mod arch;
mod attn_deltanet;
mod cache;
#[cfg(test)]
mod cache_tests;
mod deltanet;
mod doorbell;
pub mod ffi;
mod gemm;
mod gemv;
mod kernel_names;
pub mod kernels;
mod moe;
mod runtime;
mod sol_attn2;
#[cfg(test)]
mod tests;
mod xdna;

pub use arch::*;
pub use attn_deltanet::{try_bidirectional_flash_attention, try_causal_flash_attention_prefill};
pub use deltanet::{
    try_deltanet_conv1d_split_l2norm_b1_w32, try_deltanet_conv1d_split_l2norm_batched_w32,
    try_deltanet_step_128_fused_gates_batched_w32, try_deltanet_step_128_norm_q8_1_b1_w32,
    try_gemv_f32_b1_w32, try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32,
    try_gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32,
    try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32,
    try_gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32,
    try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32, try_moe_topk_softmax_b1_w32,
    try_qwen4_hc_add2_grouped_rms_norm_b1_w32, try_qwen4_hc_collapse_gated_q8_1_b1_w32,
    try_qwen4_hc_inject_grouped_rms_norm_b1_w32, try_qwen4_hc_silu_scale_q8_1_b1_w32,
    try_qwen4_ple_gated_norm_conv_in_b1_w32, try_ssm_conv1d_b1_w32, try_ssm_conv1d_batched_w32,
};
pub use doorbell::UmaDoorbell;
pub use gemm::{
    enter_fp16_rq_wmma, fp16_packed_row_stride, try_fwht32_f32_to_f16, try_geglu_fwht32_f32_to_f16,
    try_gemm_rq_128x128_f16, try_gemm_rq_fmt1_ol_128x128_f16, try_gemm_uprog24_128x128_f16,
};
pub use gemm::{
    try_gemm_bf16_packed, try_gemm_f16_packed, try_gemm_q4k_direct,
    try_gemm_q4k_direct_gate_up_swiglu, try_gemm_q6k_soa, try_gemm_q6k_soa_gate_up_swiglu,
    try_gemm_q8_0_soa, try_gemm_q8_0_soa_gate_up_act, try_gemm_q8_0_soa_gate_up_act_i8_from_f32,
    try_gemm_q8_0_soa_gate_up_act_preq_i8, try_gemm_q8_0_soa_i8_from_f32,
    try_gemm_q8_0_soa_i8_quantizing_into, try_gemm_q8_0_soa_preq_i8, try_gemm_q8_0_t1,
    try_gemm_q8_0_t1_gate_up_c, try_gemm_q8_0_t1_gate_up_c_preact, try_gemm_rq_64x128,
    try_gemm_rq_128x128, try_gemm_rq_gate_up_swiglu_64x64, try_gemm_rq_i8_from_f32,
    try_gemm_rq_preq_i8, try_gemm_uprog24_64x128, try_gemm_uprog24_128x128,
    try_gemm_uprog24_gate_up_swiglu_64x64, try_gemm_uprog24_i8_from_f32, try_gemm_uprog24_preq_i8,
};
pub use gemv::{
    try_deltanet_wy_prefill_c32_w32, try_geglu_fwht32_q8_1, try_gemv_q4k_direct_f32_batch_sdot4,
    try_gemv_q4k_direct_q8_1_gate_up_geglu_sums_sdot4,
    try_gemv_q4k_direct_q8_1_gate_up_swiglu_sums_sdot4, try_gemv_q4k_direct_q8_1_qkv_sums_sdot4,
    try_gemv_q4k_direct_q8_1_sums_sdot4, try_gemv_q6k_soa_q8_1_sdot4, try_gemv_q8_0_q8_1_sdot4,
    try_gemv_rq_f32_batch_sdot4, try_gemv_u3_u2_sdot4, try_gemv_u8_h_sdot4,
    try_gemv_uprog24_f32_batch_sdot4, try_gemv_uprog24_gate_up_geglu_sdot4,
    try_gemv_uprog24_gate_up_swiglu_sdot4, try_gemv_uprog24_hc_up_collapse_b1_w32,
    try_gemv_uprog24_sdot4, try_gemv_uprog45_gate_up_swiglu_sdot4, try_gemv_uprog45_sdot4,
    try_gemv_uprog46_gate_up_swiglu_sdot4, try_gemv_uprog46_sdot4,
    try_gemv_uspq3_gate_up_geglu_sdot4, try_gemv_uspq3_sdot4, try_quantize_f32_to_q8_1_sums_w32,
    try_sigmoid_mul_fwht32_q8_1_blocksum, try_swiglu_fwht32_q8_1_blocksum,
    try_uspq3_outlier_add_f32,
};
pub use gemv::{
    try_fwht32_q8_1_blocksum_w32, try_gemv_f32_mw_b1_w32,
    try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32,
    try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32,
    try_qsa_indexer_k_store_and_pool_b1_w32, try_qsa_set_pos_b1_w32,
};
pub use moe::{
    try_moe_stage1_u3_u2_sdot4, try_moe_stage1_uprog24_sdot4, try_moe_stage2_u3_u2_sdot4,
    try_moe_stage2_uprog24_sdot4, try_moe_supertile_build, try_moe_supertile_stage1_u3_ungated_i8,
    try_moe_supertile_stage1_uprog24, try_moe_supertile_stage1_uprog24_i8,
    try_moe_supertile_stage2_u3, try_moe_supertile_stage2_u3_i8, try_moe_supertile_stage2_uprog24,
    try_moe_supertile_stage2_uprog24_i8, try_quantize_f32_to_q8_1_w32,
};
pub use runtime::*;
pub use sol_attn2::try_sol_attn2_bidirectional_attention;
pub use xdna::*;

// Re-export shared types/constants imported via `use super::*;` across hiprtc submodules.
#[allow(unused_imports)]
use crate::kernels::backend::{Device, GpuBuffer};
#[allow(unused_imports)]
use cache::load_or_compile_hsaco;
#[cfg(test)]
#[allow(unused_imports)]
use cache::{
    evict_hsaco_cache_lru, hsaco_cache_key, hsaco_cache_path, read_hsaco_cache, write_hsaco_cache,
};
#[allow(unused_imports)]
use cubecl::hip::compute::HipServer;
#[allow(unused_imports)]
use cubecl::server::{Handle, ServerError};
#[allow(unused_imports)]
use ffi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_HOST_REGISTER_MAPPED,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS,
    HipApi, HipDevicePtr, HipEvent, HipFunction, HipModule, HipStream,
};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::ffi::{CString, c_int, c_uint, c_void};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock};
#[allow(unused_imports)]
use std::time::{Duration, Instant};
