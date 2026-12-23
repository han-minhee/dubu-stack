//! Legion-inspired logical object catalog, progressive-plane refinement dependencies,
//! generation-tagged handles, and CoW KV state transitions.

#![forbid(unsafe_code)]

pub mod key;
pub mod kv_state;
pub mod representation;
pub mod store;

pub use key::{ObjectId, ObjectKey, ObjectMutability};
pub use kv_state::{
    AccessMode, FenceToken, InstanceRef, KvState, KvTransitionError, Lease, QueueId,
    RecurrentCheckpointMeta,
};
pub use representation::{LayoutEncoding, PlacementUnit, RefinesDependency, Representation};
pub use store::{ObjectCatalog, ObjectError};

#[cfg(test)]
mod tests;
