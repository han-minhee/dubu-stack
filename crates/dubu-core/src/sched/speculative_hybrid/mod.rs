//! HybridSpec core: dynamic verification length selection, router-boundary pruning,
//! block-parallel GDN state rebuild planning, and an incremental suffix-automaton drafter.
//!
//! # Exact greedy parity invariant
//!
//! Router-boundary verification only truncates a speculative suffix ([`RouterBoundaryPlan`]).
//! Every kept token `0..kept_len` executes all of its true top-k experts unmodified; no expert
//! is dropped, masked, renormalized, or approximated for any kept token. Consequently the
//! target logits for kept positions are identical to autoregressive decoding at those
//! positions, and sequential greedy argmax matching emits the exact same token sequence and
//! KV/recurrent state as autoregressive decoding.
//!
//! # GDN delta rule convention
//!
//! A recurrent layer state `S` has shape `[n_heads, key_dim, val_dim]` (`key_dim` rows,
//! `val_dim` columns). For token `t` with query `q_t` (key space), key `k_t` (key space),
//! value `v_t` (value space), decay `gamma_t`, and gate `beta_t`:
//!
//! ```text
//! S_t = gamma_t * (I - beta_t * k_t k_t^T) * S_{t-1} + beta_t * k_t v_t^T
//! y_t = S_t^T * q_t
//! ```
//!
//! Over a chunk the recurrence is affine: `S_end = A_chunk * S_start + B_chunk`, allowing
//! block-parallel verification with zero persistent state writes and a single boundary
//! rebuild on commit.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

pub(super) const MIN_STEP_MS: f64 = 1e-9;

pub(super) fn sanitize_nonneg_finite(v: f64) -> f64 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

pub(super) fn sanitize_unit(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

mod cost_model;
mod gdn;
mod router_boundary;
mod sam;
#[cfg(test)]
mod tests;

pub use cost_model::{DynamicVerifyLengthSelector, VerifyCostModel, VerifyLengthDecision};
pub use gdn::{
    GdnCommitStrategy, GdnRebuildPlan, GdnState, GdnStateRebuildPlanner, GdnStepInputs,
    GdnVerifyResult,
};
pub use router_boundary::{
    RouterBoundaryPlan, RouterBoundaryVerifier, plan_router_boundary_verify,
};
pub use sam::{IncrementalSuffixAutomaton, SuffixAutomatonConfig, SuffixDraftProposal};
