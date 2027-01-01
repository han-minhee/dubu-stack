//! Allocation-free steady-state decode `ExecutionScheduler`, SSD-LLaMA expert row-grouping,
//! split-submit dual-slice NPU execution, and speculative rollback coordinator.

#![forbid(unsafe_code)]

pub mod hybrid_spec;
pub mod scheduler;
pub mod speculative_hybrid;

pub use hybrid_spec::{HybridSpecController, HybridSpecStepPlan, HybridSpecTelemetry};
pub use scheduler::{
    DecodeMetadataBuffer, DecodeStepInput, DecodeStepOutcome, ExecutionScheduler,
    PrefillExpertGroup, RollbackReport, SchedError, group_prefill_tokens_by_expert,
};

#[cfg(test)]
mod tests;
