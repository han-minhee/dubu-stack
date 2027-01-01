//! Host-only core types, quantization math, topology, ledger, HAL, scheduler, simulation, GGUF, and extension registries.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

pub mod core;
pub mod gguf;
pub mod hal;
pub mod ledger;
pub mod objects;
pub mod plan;
pub mod residency;
pub mod sched;
pub mod sim;
pub mod topo;
