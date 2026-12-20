//! candle-based CPU backend: implements `cobble_core::Backend` over a vendored
//! copy of candle-transformers' quantized qwen2 model, refactored to expose
//! per-layer-span execution.

mod convert;
mod model;

pub use model::CpuBackend;
