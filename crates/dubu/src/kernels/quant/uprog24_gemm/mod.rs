mod dispatch;
mod dp4a_tiled;
mod fused;
mod helpers;
mod wmma;

pub use dispatch::gemm_uprog24_full;
pub use dispatch::gemv_uprog24_full;
pub(crate) use dp4a_tiled::gemm_uprog24_full_cmma8_64x8_metal_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_cmma8_64x16_metal_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_cmma8_64x32_4sg_bk64_metal_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_cmma8_64x32_metal_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_cmma8_64x64_metal_kernel;
pub use dp4a_tiled::gemm_uprog24_full_q8_1_dp4a;
pub(crate) use dp4a_tiled::gemm_uprog24_full_tiled_f32_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_xmx_64x64_bk64_256t_kernel;
pub(crate) use dp4a_tiled::gemm_uprog24_full_xmx_64x64_kernel;
pub use fused::gemm_uprog24_gate_up_swiglu_wmma;
pub use fused::gemm_uprog24_wmma_hc_up_collapse_w32;
pub use fused::gemm_uprog24_wmma_hc_up_collapse_w32_slim;
pub(crate) use helpers::dequant_uprog24_half_magic;
pub(crate) use helpers::dequant_uprog24_half_magic_v4;
pub(crate) use helpers::pack_f32_v4;
pub(crate) use helpers::store_f16_vec4;
pub(crate) use helpers::store_uprog_col4;
pub(crate) use helpers::store_zero_f16_vec4;
pub(crate) use helpers::u4_to_f32_unsigned_magic;
pub(crate) use wmma::gemm_uprog24_full_wmma_64x128_k64_kernel;
pub(crate) use wmma::gemm_uprog24_full_wmma_128x128_k32_kernel;
pub(crate) use wmma::gemm_uprog24_full_wmma_tile16_kernel;
pub(crate) use wmma::gemm_uprog24_full_wmma_tile32_k64_kernel;
pub(crate) use wmma::gemm_uprog24_full_wmma_tile64_k64_kernel;

// CUDA matrix loads require 16-byte rows. Other backends use four half
// elements of padding to reduce bank conflicts.
#[inline]
fn wmma_stride(dev: &crate::kernels::backend::Device, tile_k: usize) -> usize {
    dev.wmma_f16_stride(tile_k)
}
