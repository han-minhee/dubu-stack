//! Shared GPU primitives, quantized linear dispatch, and checkpoint helpers
//! for native diffusion transformer (DiT) and ViT VAE execution.
//!
//! All kernels live inside `models::diffusion` and reuse `dubu`'s existing
//! `WeightMatrix` WMMA GEMM paths (`F32`, `F16Packed`, `Bf16Packed`, `Q8_0SoA` /
//! W8A8 INT8, `Q4KDirect`), `kernels::attention::bidirectional_flash_attention`,
//! `kernels::norm::{rms_norm, layer_norm_adaln_modulate, residual_gated_add}`,
//! and `kernels::activation::{fused_swiglu, sigmoid_mul}`.

mod fp8_w8a8;
#[cfg(all(feature = "hip", target_os = "linux"))]
mod hiprtc;
mod io;
mod kernels;
mod linear;
mod radial_kernel;
mod rope;
#[cfg(test)]
mod tests;

pub const MAX_PLANES_PER_CUBE: usize = 32;
/// Safe 1D kernel element chunk size (keeps `cubes_x <= 32768 < 65535`).
pub const SAFE_ELEM_CHUNK: usize = 8 * 1024 * 1024;

pub use fp8_w8a8::{gemm_fp8_e4m3_gpu, gemm_w8a8_per_row_f32_gpu};
pub use io::{
    StTensorMeta, decode_st_bytes_to_f32, dequant_gguf_matrix_f32, read_gguf_f32_vec,
    read_opt_st_f32, read_safetensors_header, read_safetensors_header_with_limit, read_st_f32,
    read_st_raw_bytes,
};
pub use kernels::{
    add_bias_rows, add_inplace_gpu, bidirectional_attention_gpu, concat_rows_gpu, copy_gpu,
    fused_swiglu_chunked, layer_norm_dual_stream_modulate_gpu, regular_hadamard_quantize_q8_1_gpu,
    regular_hadamard_rows_gpu, residual_dual_stream_gated_add_gpu, rms_norm_modulate_gpu,
    sigmoid_mul_chunked, split_gate_up_swiglu_gpu, split_qkv_gpu, split_rows_gpu, sub_gpu,
};
pub use kernels::{grid_2d, norm_cube_dim, silu_f32};
pub use linear::{
    GpuGemmScratch, GpuLinear, GpuLinearBacking, GpuWeightFormat, forward_shared_input,
    forward_swiglu_pair,
};
pub use radial_kernel::{GpuRadialSchedule, radial_bidirectional_attention_gpu};
pub use rope::{
    RopeCoord3D, apply_3d_rope_gpu, apply_rotary_tables_cpu, apply_rotary_tables_gpu,
    build_joint_2d_rope_tables, rms_norm_3d_rope_inplace_gpu, rms_norm_rotary_tables_inplace_gpu,
    sinusoidal_timestep_embedding, upload_rope_coords_3d,
};
#[cfg(test)]
pub use tests::try_test_device;
