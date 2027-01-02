//! AMD XDNA / XDNA 2 (`AIE2P`) NPU backend: DRM ioctls, `bfp16ebs8` codec,
//! transaction-sequence generator, and dynamic `libdubu_xrt_bridge.so` executor.

mod bfp16;
mod ioctl;
#[cfg(target_os = "linux")]
pub mod linux_xrt;
mod tx_seq;

#[cfg(test)]
mod tests;

pub use bfp16::*;
pub use ioctl::*;
pub use tx_seq::gen_bfp16_gemm_seq;
