//! Allocation-free steady-state decode `ExecutionScheduler`, SSD-LLaMA expert row-grouping,
//! split-submit dual-slice NPU execution, and speculative rollback coordinator.

#![forbid(unsafe_code)]

pub mod scheduler;

pub use scheduler::{
    DecodeMetadataBuffer, DecodeStepInput, DecodeStepOutcome, ExecutionScheduler,
    PrefillExpertGroup, RollbackReport, SchedError, group_prefill_tokens_by_expert,
};

#[cfg(test)]
mod tests;
