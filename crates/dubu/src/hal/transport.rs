use crate::objects::{InstanceRef, Lease};
use crate::topo::{AllocDomain, TransferMechanism};
use serde::{Deserialize, Serialize};

use crate::hal::progress::HalError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportCapabilities {
    pub mechanism: TransferMechanism,
    pub verified: bool,
    pub supports_gpudirect_rdma: bool,
    pub max_msg_bytes: u64,
    pub eff_bw_bytes_per_sec: f64,
    pub fixed_latency_us: f64,
}

#[derive(Debug, Clone)]
pub struct TransportCompletion {
    pub req_id: u64,
    pub inst: InstanceRef,
    pub bytes: usize,
    pub result: Result<(), HalError>,
}

/// Coarse-object explicit transport interface for remote memory (`BackingKind::Remote`,
/// `CoherenceMode::NoneExplicitCopyOnly`). No page-faulting DSM semantics.
pub trait TransportBackend: Send + Sync {
    fn capabilities(&self) -> TransportCapabilities;
    fn remote_alloc_domain(&self) -> AllocDomain;
    fn submit_send(&self, src: &Lease, payload: &[u8]) -> Result<u64, HalError>;
    fn submit_recv(&self, dst: &Lease) -> Result<u64, HalError>;
    fn poll_completions(&self, out: &mut Vec<TransportCompletion>);
}
