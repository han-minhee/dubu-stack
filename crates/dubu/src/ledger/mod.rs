//! Dual-quota alias-deduplicated physical/domain memory ledger, atomic reservations,
//! cgroup v2 page-cache budget controller, NVMe daily TBW guard, and host admission.

#![forbid(unsafe_code)]

pub mod admission;
pub mod budget;
pub mod cgroup;

pub use admission::{
    AdmissionDecision, HostMemorySnapshot, ThermalLimits, evaluate_host_admission,
};
pub use budget::{
    AllocationKind, BackingUsageSnapshot, BackpressureAction, BudgetLedger, BudgetRejectReason,
    DomainUsageSnapshot, PhysicalAllocId, ReservationOp, ReservationReceipt, ReservationTxn,
};
pub use cgroup::{
    CgroupMemorySample, DualPathRoutingAdvice, MemoryPressureLevel, PageCacheBudgetController,
};

#[cfg(test)]
mod tests;
