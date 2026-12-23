//! Dual-quota alias-deduplicated physical/domain memory ledger, atomic reservations,
//! cgroup v2 page-cache budget controller, NVMe daily TBW guard, and host admission.

#![forbid(unsafe_code)]

pub mod admission;
pub mod cgroup;
pub mod ledger;

pub use admission::{
    AdmissionDecision, HostMemorySnapshot, ThermalLimits, evaluate_host_admission,
};
pub use cgroup::{
    CgroupMemorySample, DualPathRoutingAdvice, MemoryPressureLevel, PageCacheBudgetController,
};
pub use ledger::{
    AllocationKind, BackingUsageSnapshot, BackpressureAction, BudgetLedger, BudgetRejectReason,
    DomainUsageSnapshot, PhysicalAllocId, ReservationOp, ReservationReceipt, ReservationTxn,
};

#[cfg(test)]
mod tests;
