//! Quarantined deterministic discrete-event topology simulator, Belady MIN oracle,
//! fault injection, and the 6 RFC Section G controlled ablations.
//!
//! Every emitted graph and metric carries [`crate::topo::ProvenanceTag::Simulated`] so it is
//! hard-rejected by physical `ResourceGraph::validate(false)` and `BudgetLedger::new(_, false)`.

#![forbid(unsafe_code)]

pub mod ablations;
pub mod backend;
pub mod cache_sim;
pub mod clock;
pub mod oracle;

pub use ablations::{AblationReport, AblationResult, run_all_six_ablations};
pub use backend::{FaultInjectionConfig, SimNpuSlice, SliceTraceEvent, VirtualTopologyBackend};
pub use cache_sim::{
    CachePolicyAblationReport, CachePolicyMetrics, POLICY_BELADY_MIN, POLICY_LFU, POLICY_LRU,
    POLICY_S3_FIFO, POLICY_S3_FIFO_GHOST, generate_zipf_scan_moe_trace, run_cache_policy_ablation,
};
pub use clock::SimClock;
pub use oracle::{BeladyResult, belady_min_oracle};

#[cfg(test)]
mod tests;
