//! CubeCL GPU and CPU compute kernels for attention, GEMM/GEMV, MoE, RoPE, norms, and quantization.

// Lints triggered by CubeCL #[cube] macro expansion.
#![allow(
    clippy::manual_is_multiple_of,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

pub mod activation;
pub mod attention;
pub mod backend;
pub mod conv;
pub(crate) mod cpu_dense;
#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
mod cpu_q8;
pub mod cuda;
pub mod deltanet;
pub mod embedding;
pub(crate) mod env;
pub mod fp16_util;
pub mod gemm;
pub mod gemv;
pub mod hal;
#[cfg(all(feature = "hip", target_os = "linux"))]
pub mod hiprtc;
pub mod hyperconn;
pub mod indexer;
pub mod lora;
pub mod metal;
pub mod moe;
pub mod norm;
pub mod q4k_scales;
pub mod quant;
pub mod rope;
pub mod sampling;
pub mod shortconv;
pub mod stream;
pub mod t1;
pub use t1::{diet as t1_diet, gate_up as t1_gate_up, layout as t1_layout};
pub mod tunables;

pub use backend::{
    BackendPreference, Device, GpuBuffer, GpuGraph, GpuWeightBudgetGuard, KernelError, Result,
};
pub use hal::{
    COMPUTE_QUEUE, CubeclHalDevice, CubeclHalProgress, CubeclQueue, TRANSFER_D2H_QUEUE,
    TRANSFER_H2D_QUEUE,
};

pub use stream::{stream_copy_vec4, stream_read_vec4};

#[cfg(test)]
mod tests;
