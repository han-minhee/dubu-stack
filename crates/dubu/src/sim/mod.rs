//! Quarantined deterministic discrete-event topology simulator, Belady MIN oracle,
//! fault injection, and the 6 RFC Section G controlled ablations.
//!
//! Every emitted graph and metric carries [`crate::topo::ProvenanceTag::Simulated`] so it is
//! hard-rejected by physical `ResourceGraph::validate(false)` and `BudgetLedger::new(_, false)`.

#![forbid(unsafe_code)]

pub mod ablations;
pub mod backend;
pub mod clock;
pub mod oracle;

pub use ablations::{AblationReport, AblationResult, run_all_six_ablations};
pub use backend::{FaultInjectionConfig, SimNpuSlice, SliceTraceEvent, VirtualTopologyBackend};
pub use clock::SimClock;
pub use oracle::{BeladyResult, belady_min_oracle};

#[cfg(test)]
mod tests;
