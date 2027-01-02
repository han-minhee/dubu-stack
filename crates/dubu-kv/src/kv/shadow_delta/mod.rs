//! ShadowKV and DeltaKV pure-Rust KV compression structures.
//!
//! - **ShadowKV**: online per-sequence pre-RoPE truncated SVD key compression (deterministic
//!   power iteration with modified Gram-Schmidt re-orthogonalization), sparse 0.2–0.3%
//!   outlier V retention, and chunk landmark scoring with oracle overlap tracking.
//! - **DeltaKV**: strided full-precision reference tokens with low-energy 4-bit residual
//!   quantization across every `head_dim` channel (no V-channel pruning).
//!
//! All byte accounting is explicit: compressed bytes are the exact payloads stored in the
//! structures below compared against raw FP16 KV bytes.

#![forbid(unsafe_code)]

use half::f16;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default static outlier retention fraction for ShadowKV V values (0.25%).
pub const DEFAULT_OUTLIER_FRACTION: f32 = 0.0025;
/// Lower bound for static outlier retention (0.2%).
pub const MIN_OUTLIER_FRACTION: f32 = 0.002;
/// Upper bound for static outlier retention (0.3%).
pub const MAX_OUTLIER_FRACTION: f32 = 0.003;
/// Stored byte size of one sparse outlier entry: `token_idx: u32` + `chan_idx: u16` +
/// `value_bits: u16`.
pub const OUTLIER_ENTRY_BYTES: usize = 8;
/// Per-landmark metadata bytes (`chunk_index`, `start_token`, `token_count` as `usize` each).
pub const LANDMARK_META_BYTES: usize = 3 * std::mem::size_of::<usize>();
/// Bytes per ShadowKV coordinate scale (`f16`).
pub const SHADOW_SCALE_BYTES: usize = 2;
/// Bytes per DeltaKV residual group scale (`f32`).
pub const DELTA_SCALE_BYTES: usize = 4;

/// Errors produced by ShadowKV configuration or input validation.
#[derive(Debug, Error)]
pub enum ShadowKvError {
    #[error("invalid ShadowKV config: {0}")]
    InvalidConfig(String),
    #[error("invalid ShadowKV input: {0}")]
    InvalidInput(String),
}

/// Errors produced by DeltaKV configuration or input validation.
#[derive(Debug, Error)]
pub enum DeltaKvError {
    #[error("invalid DeltaKV config: {0}")]
    InvalidConfig(String),
    #[error("invalid DeltaKV input: {0}")]
    InvalidInput(String),
}

pub(super) fn validate_outlier_fraction(fraction: f32) -> Result<(), ShadowKvError> {
    if !fraction.is_finite() || !(MIN_OUTLIER_FRACTION..=MAX_OUTLIER_FRACTION).contains(&fraction) {
        return Err(ShadowKvError::InvalidConfig(format!(
            "outlier_fraction={fraction} outside [{MIN_OUTLIER_FRACTION}, {MAX_OUTLIER_FRACTION}]"
        )));
    }
    Ok(())
}

pub(super) fn cosine_similarity_norm(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

mod basis;
mod delta;
mod shadow_cache;
mod shadow_types;
#[cfg(test)]
mod tests;

pub use basis::ShadowKvBasis;
pub use delta::{
    DeltaKvBlock, DeltaKvCache, DeltaKvConfig, DeltaKvStats, ReferencePrecision, ReferenceVector,
};
pub use shadow_cache::ShadowKvCache;
pub use shadow_types::{
    ChunkLandmark, OutlierEntry, OutlierRetention, ShadowKvConfig, ShadowKvStats,
};
