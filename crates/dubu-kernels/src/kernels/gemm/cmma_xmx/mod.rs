use super::kquants::decode_q4k_direct_scales_gemm;
use super::swizzle_tile_packed;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo, unpack_f16_pair};
use crate::kernels::q4k_scales::{
    q4k_soa_is_compact, unpack_q4k_compact_chunk, unpack_q4k_compact_sub,
};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::f16;

// Intel XMX `8x16x16` (`f16 x f16 -> f32`) cooperative matrix kernels.
// Default tile: `BM = 64, BN = 64, BK = 32` (`LDK = 40` pad=8 avoids 16-bank conflicts on 32-bank
// Xe SLM, `14.0 KiB` SLM) for SoA/iGPU formats, and `BK = 64` (`LDK = 64` pad=0, `20.0 KiB` SLM,
// `256t`) scaled by SLM/L2 tier. Supports both SIMD16 and SIMD32 via comptime specialization.

const LDK32: usize = 40;
const LDK32_U32: u32 = 40;
const SH32_LEN: usize = 64 * LDK32;

const LDK64: usize = 72;
const LDK64_U32: u32 = 72;
const SH64_LEN: usize = 64 * LDK64;

mod steps;
pub use steps::{cmma_xmx_load_x_64x32, cmma_xmx_step_bk32, store_xmx_64x64_tiles, zero_xmx_acc};
use steps::{
    cmma_xmx_load_x_bm_32, cmma_xmx_load_x_bm_64, cmma_xmx_step_bm_bk32, cmma_xmx_step_bm_bk64,
    store_xmx_64x64_swiglu_tiles, store_xmx_bm_64_swiglu_tiles, store_xmx_bm_64_tiles,
    store_xmx_tile, store_xmx_tile_swiglu,
};
mod k_bk64_bk32;
use k_bk64_bk32::{
    gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk64_kernel, gemm_q4k_direct_xmx_64x64_bk64_kernel,
    gemm_q6k_gate_up_swiglu_xmx_64x64_bk32_kernel, gemm_q6k_soa_xmx_64x64_bk32_kernel,
    gemm_q8_0_soa_xmx_64x64_bk32_kernel,
};
mod k_256t_pad0;
pub use k_256t_pad0::{can_use_xmx, can_use_xmx_256t_pad0, can_use_xmx_rq_bk64_256t};
use k_256t_pad0::{
    cmma_xmx_load_x_64x64_pad0, cmma_xmx_load_x_bm_64_pad0, cmma_xmx_step_bk64_256t_2x2,
    cmma_xmx_step_bm_bk64_256t, gemm_q4k_direct_gate_up_swiglu_xmx_64x64_bk32_256t_kernel,
    gemm_q4k_direct_xmx_64x64_bk64_256t_kernel, store_xmx_2x2_tiles, store_xmx_bm_2x2_tiles,
};
mod k_small_m_coop;
pub use k_small_m_coop::{IntelXmxCoopWMode, intel_xmx_coop_w_mode};
use k_small_m_coop::{
    gemm_q4k_direct_xmx_64x64_bk64_coop_256t_kernel, gemm_q4k_soa_xmx_64x64_bk64_coop_256t_kernel,
};
mod k_soa_256t;
use k_soa_256t::{
    gemm_q4k_soa_xmx_64x64_bk64_256t_kernel, gemm_q6k_soa_xmx_64x64_bk64_256t_kernel,
    gemm_q8_0_soa_xmx_64x64_bk64_256t_kernel,
};
mod dit_quant;
pub use dit_quant::{
    DitQuantDispatch, can_use_xmx_i8, fp8_e4m3fn_decode_f32_host, i8_byte_decode_f32_host,
    select_dit_quant_dispatch, try_gemm_fp8_e4m3_xmx_or_tiled, try_gemm_w8a8_per_row_xmx_or_tiled,
};
mod dispatch;
use dispatch::select_xmx_bm;
pub(in crate::kernels::gemm) use dispatch::{
    try_gemm_q4k_direct_gate_up_swiglu_xmx, try_gemm_q4k_direct_xmx, try_gemm_q4k_soa_xmx,
    try_gemm_q5k_soa_xmx, try_gemm_q6k_gate_up_swiglu_xmx, try_gemm_q6k_soa_xmx,
    try_gemm_q8_0_soa_xmx,
};
