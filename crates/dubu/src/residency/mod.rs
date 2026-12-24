//! Unified residency ownership boundary combining physical slot allocation, zero-copy UMA
//! alias leasing, generation-tagged async I/O completion handling, frequency/recency eviction,
//! and two-phase fence-safe reclamation.

#![forbid(unsafe_code)]

pub mod allocator;
pub mod cache_policy;
pub mod engine;
pub mod retire;

pub use allocator::{AllocError, DomainPoolStats, PoolAllocator};
pub use cache_policy::{CacheEntryMeta, FreqRecencyPolicy};
pub use engine::{
    CompletionOutcome, FormatConverter, ResidencyEngine, ResidencyError, ResidencyStats,
};
pub use retire::{ReclaimStats, RetireQueue, RetiredSlot};

#[cfg(test)]
mod tests;
