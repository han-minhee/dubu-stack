use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{unpack_q4k_compact_chunk, unpack_q6k_compact_pair};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

mod steps;
pub(in crate::kernels::gemm) use steps::store_sh_x_f16_v4;
pub(crate) use steps::{
    cmma8_8x8_step_bk32, cmma8_16x8_step_bk32, cmma8_16x16_step_bk32, cmma8_64x64_step_bk32,
    cmma8_load_x_8x32_256t, cmma8_load_x_16x32_256t, cmma8_load_x_32x32, cmma8_load_x_64x32,
    store_cmma8_8x8_tile, store_cmma8_16x8_tiles, store_cmma8_16x16_tiles, store_cmma8_64x64_tiles,
};
mod k64x64;
pub(in crate::kernels::gemm) use k64x64::{
    gemm_f16_packed_cmma8_64x64_metal_kernel, gemm_q4_0_cmma8_64x64_metal_kernel,
    gemm_q8_0_cmma8_64x64_metal_kernel,
};
mod k64x64_kquant;
pub(in crate::kernels::gemm) use k64x64_kquant::{
    gemm_q4k_cmma8_64x64_metal_kernel, gemm_q6k_cmma8_64x64_metal_kernel,
};
mod k64x32;
pub(in crate::kernels::gemm) use k64x32::{
    gemm_q4k_cmma8_64x32_metal_kernel, gemm_q6k_cmma8_64x32_metal_kernel,
    gemm_q8_0_cmma8_64x32_metal_kernel,
};
mod k64x32_4sg;
pub(crate) use k64x32_4sg::{
    cmma8_64x32_4sg_step_bk32, cmma8_load_x_32x32_128t, cmma8_load_x_32x64_128t,
};
pub(in crate::kernels::gemm) use k64x32_4sg::{
    gemm_q4k_cmma8_64x32_4sg_metal_kernel, gemm_q6k_cmma8_64x32_4sg_metal_kernel,
};
mod k64x32_4sg_bk64;
pub(crate) use k64x32_4sg_bk64::cmma8_64x32_4sg_step_bk64;
pub(in crate::kernels::gemm) use k64x32_4sg_bk64::gemm_q4k_cmma8_gate_up_swiglu_4sg_bk64_metal_kernel;
mod k64x32_4sg_bk64_kquant;
pub(in crate::kernels::gemm) use k64x32_4sg_bk64_kquant::{
    gemm_q4k_cmma8_64x32_4sg_bk64_metal_kernel, gemm_q6k_cmma8_64x32_4sg_bk64_metal_kernel,
    gemm_q8_0_cmma8_64x32_4sg_bk64_metal_kernel, gemm_q8_0_cmma8_64x32_4sg_metal_kernel,
};
