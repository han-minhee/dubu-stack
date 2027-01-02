//! Selective decode-only persistent megakernel planning, static MAGOS queue-cycle
//! verification, GPU indirect dispatch descriptor encoding, and deterministic CPU
//! parity simulation.
//!
//! This module is pure host logic: no CUDA/HIP/WGPU calls and no `unsafe`. It plans
//! decode-only MoE task graphs split across a scheduler queue, worker queue, and a
//! protected media/audio CU reservation, verifies both data-dependency and
//! cross-queue wait/signal acyclicity before launch, and serializes ABI-safe
//! indirect dispatch commands and task headers.

#![forbid(unsafe_code)]

mod acyclic;
mod config;
mod dispatch;
mod graph;
mod profile;
mod sim;
#[cfg(test)]
mod tests;

pub use acyclic::*;
pub use config::*;
pub use dispatch::*;
pub use graph::*;
pub use profile::*;
pub use sim::*;
