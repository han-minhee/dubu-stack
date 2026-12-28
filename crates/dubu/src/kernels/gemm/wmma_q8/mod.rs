mod dispatch;
mod fused;
mod tiles;
mod wave32;
mod wave64;

pub use dispatch::gemm_q8_0_soa;
pub use dispatch::gemm_q8_0_soa_strided;
pub use dispatch::gemm_q8_0_soa_with_prequantized_scratch;
pub use dispatch::gemm_q8_0_soa_with_scratch;
#[cfg(test)]
pub(crate) use dispatch::wmma_q8_use_128_tile;
pub use fused::gemm_q8_0_gate_up_swiglu_wmma;
pub use fused::gemm_q8_0_q8_1_hc_up_collapse_q8_1;
pub(crate) use tiles::load_wmma_64x128_bk64_tile;
pub(crate) use tiles::load_wmma_128x128_bk32_tile;
pub(crate) use tiles::wmma_run_wave32;
pub(crate) use tiles::wmma_run_wave64;
pub(crate) use wave32::gemm_q8_0_wmma_64x128_bk64_w32_kernel;
pub(crate) use wave32::gemm_q8_0_wmma_64x128_w32_kernel;
pub(crate) use wave32::gemm_q8_0_wmma_128x128_w32_kernel;
pub(crate) use wave64::gemm_q8_0_wmma_64x128_kernel;
pub(crate) use wave64::gemm_q8_0_wmma_64x128_w64_kernel;
pub(crate) use wave64::gemm_q8_0_wmma_128x128_w64_kernel;
