//! Qwen4 MoE prefill "expert super-tile" dispatch (HIPRTC fast path).
//!
//! Controlled via `DUBU_QWEN4_MOE_SUPERTILE=<level>`:
//!   0: legacy CubeCL tile16 path
//!   1: parallel super-tile + legacy tile16 metadata builder only (legacy WMMA kernels)
//!   2: + HIPRTC FP16 super-tile stage 1 (gate+up+SwiGLU+FWHT-32), legacy stage 2
//!   3: + HIPRTC FP16 super-tile stage 2 (DQ4 and DQ3 down_proj), fused reduce
//!      [default on HIP for `batch >= 128`]
//!   4: HIPRTC INT8 WMMA super-tile (BM=32, 21.0 KiB LDS -> 3 WGs/CU, fused FWHT-32+Q8_1)
//!      [opt-in via `DUBU_QWEN4_MOE_SUPERTILE=4`]
//!
//! `DUBU_QWEN4_MOE_SUPERTILE_MIN_BATCH` overrides the `128` batch cutoff.
//! `DUBU_QWEN4_MOE_SUPERTILE_ATOMIC=1` enables fused weighted `atomicAdd` reduce in stage 2.
//! `DUBU_QWEN4_MOE_SUB_PROFILE=1` enables synced per-sub-stage timers printed to stderr
//! (`[moe-sub ...]`).

mod config;
mod descriptor;
mod dq3;
mod dq4;
mod nemochonk;
mod streamk;
#[cfg(test)]
mod tests;

pub use config::*;
pub use dq3::qwen4_dq3_moe_forward_supertile;
pub use dq4::qwen4_dq4_moe_forward_supertile;
pub use nemochonk::nemochonk_dq3_dq4_moe_forward_supertile;
