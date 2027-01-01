use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::topo::ids::{
    AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups, LinkId,
};

#[derive(Debug, Error)]
pub enum TopoError {
    #[error("simulated provenance is forbidden in physical runtime context: {0}")]
    SimulatedRejected(String),
    #[error("unknown {kind} id {id}")]
    UnknownId { kind: &'static str, id: u32 },
    #[error("duplicate {kind} id {id}")]
    DuplicateId { kind: &'static str, id: u32 },
    #[error("invalid capacity configuration: {0}")]
    InvalidCapacity(String),
    #[error("invalid topology configuration: {0}")]
    InvalidConfig(String),
    #[error("topology discovery I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Origin tag distinguishing physical hardware measurements from synthetic simulation data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProvenanceTag {
    VendorSpec,
    OsDiscovery {
        source: String,
    },
    MicrobenchMeasured {
        rev: String,
        timestamp_unix: u64,
        cold: bool,
    },
    /// Quarantined to `dubu-sim`; hard-rejected by physical `ResourceGraph::validate(false)`.
    Simulated {
        seed: u64,
        model_ver: u16,
    },
}

impl ProvenanceTag {
    pub const fn is_simulated(&self) -> bool {
        matches!(self, Self::Simulated { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoherenceMode {
    HardwareCoherent,
    ExplicitCacheSync,
    ImmutableShared,
    NoneExplicitCopyOnly,
}

impl CoherenceMode {
    pub const fn allows_zero_copy_alias(self) -> bool {
        matches!(self, Self::HardwareCoherent | Self::ImmutableShared)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackingKind {
    Hbm,
    Gddr,
    LpddrUma,
    DdrNuma,
    CxlType3,
    CustomVolatile,
    Nvme,
    CustomStorage,
    Sata,
    Hdd,
    Remote,
}

impl BackingKind {
    pub const fn is_volatile(self) -> bool {
        matches!(
            self,
            Self::Hbm
                | Self::Gddr
                | Self::LpddrUma
                | Self::DdrNuma
                | Self::CxlType3
                | Self::CustomVolatile
        )
    }

    pub const fn is_storage(self) -> bool {
        matches!(
            self,
            Self::Nvme | Self::CustomStorage | Self::Sata | Self::Hdd
        )
    }

    pub const fn is_remote(self) -> bool {
        matches!(self, Self::Remote)
    }
}

/// Independent physical backing pool whose total capacity cannot be exceeded across all aliases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackingGroup {
    pub id: BackingGroupId,
    pub name: String,
    pub kind: BackingKind,
    pub physical_bytes: u64,
    pub os_reserved_bytes: u64,
    pub endurance_budget_bytes_per_day: Option<u64>,
    pub allocatable_subregions: bool,
    pub fast_interleaved_bytes: Option<u64>,
    pub slow_tail_bytes: u64,
    pub provenance: ProvenanceTag,
}

impl BackingGroup {
    pub fn usable_bytes(&self) -> u64 {
        self.physical_bytes.saturating_sub(self.os_reserved_bytes)
    }
}

/// OS/driver-exposed allocator heap mapped to exactly one [`BackingGroup`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocDomain {
    pub id: AllocDomainId,
    pub name: String,
    pub backing: BackingGroupId,
    pub alignment_bytes: u64,
    pub domain_cap_bytes: Option<u64>,
    pub pinned_dma_capable: bool,
    pub direct_io_capable: bool,
    pub supports_inline_bypass: bool,
    pub virtual_addr_space: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeKind {
    Cpu,
    IntegratedGpu,
    DiscreteGpu,
    Npu,
    CustomAccelerator,
    RemoteWorker,
}

impl ComputeKind {
    pub const fn is_accelerator(self) -> bool {
        matches!(
            self,
            Self::IntegratedGpu | Self::DiscreteGpu | Self::Npu | Self::CustomAccelerator
        )
    }
}

/// Extended accelerator precision, tile, SRAM, and async/zero-copy capability metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComputeCapabilities {
    #[serde(default)]
    pub bf16_tflops: f64,
    #[serde(default)]
    pub fp8_tflops: f64,
    #[serde(default)]
    pub fp4_tflops: f64,
    #[serde(default)]
    pub int4_tops: f64,
    #[serde(default)]
    pub sram_bytes: u64,
    #[serde(default)]
    pub native_tile_m: u32,
    #[serde(default)]
    pub native_tile_n: u32,
    #[serde(default)]
    pub native_tile_k: u32,
    #[serde(default)]
    pub supports_zero_copy_dmabuf: bool,
    #[serde(default)]
    pub supports_async_queues: bool,
    #[serde(default)]
    pub isa_tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeNode {
    pub id: ComputeNodeId,
    pub name: String,
    pub kind: ComputeKind,
    pub effective_tflops_fp16: f64,
    pub effective_tops_int8: f64,
    pub dispatch_overhead_us: f64,
    pub max_power_watts: Option<f32>,
    pub contention_groups: InlineContentionGroups,
    pub provenance: ProvenanceTag,
}

/// Zero-copy accessibility edge binding a [`ComputeNode`] to an [`AllocDomain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MappingAlias {
    pub compute: ComputeNodeId,
    pub domain: AllocDomainId,
    pub coherence: CoherenceMode,
    pub effective_bw_bytes_per_sec: f64,
    pub fixed_latency_us: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferMechanism {
    ZeroCopyView,
    Memcpy,
    Dma,
    IoUringFixed,
    IoUringCmd,
    CuFile,
    P2pDma,
    Tcp,
    Usb4Ip,
    Usb4Rdma,
    Roce,
}

impl TransferMechanism {
    pub const fn is_zero_copy(self) -> bool {
        matches!(self, Self::ZeroCopyView)
    }

    pub const fn is_remote(self) -> bool {
        matches!(self, Self::Tcp | Self::Usb4Ip | Self::Usb4Rdma | Self::Roce)
    }
}

/// Directed data-movement edge between two [`AllocDomain`]s.
///
/// Edges remain `verified: false` until runtime probing confirms availability.
/// Unverified edges are excluded from routing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkEdge {
    pub id: LinkId,
    pub name: String,
    pub src: AllocDomainId,
    pub dst: AllocDomainId,
    pub mechanism: TransferMechanism,
    pub coherence: CoherenceMode,
    pub eff_bw_bytes_per_sec: f64,
    pub fixed_latency_us: f64,
    pub min_efficient_bytes: u64,
    pub max_queue_depth: u16,
    pub contention_groups: InlineContentionGroups,
    pub supports_multi_hop: bool,
    pub verified: bool,
    pub provenance: ProvenanceTag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentionKind {
    MemController,
    PcieRoot,
    NvmeCtrl,
    NicPort,
    PackageTdp,
}

/// Shared bandwidth or power envelope coupled across multiple links and compute engines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContentionGroup {
    pub id: ContentionGroupId,
    pub name: String,
    pub kind: ContentionKind,
    pub agg_bw_bytes_per_sec: f64,
    pub max_power_watts: Option<f32>,
    pub active_load_ewma: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferRoute {
    pub hops: Vec<LinkId>,
    pub is_zero_copy_alias: bool,
    pub estimated_latency_us: f64,
    pub bottleneck_bw_bytes_per_sec: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResourceGraph {
    pub backing_groups: Vec<BackingGroup>,
    pub alloc_domains: Vec<AllocDomain>,
    pub compute_nodes: Vec<ComputeNode>,
    pub mapping_aliases: Vec<MappingAlias>,
    pub links: Vec<LinkEdge>,
    pub contention_groups: Vec<ContentionGroup>,
}

#[derive(Clone, Copy)]
struct HeapState {
    cost_us: f64,
    domain: AllocDomainId,
    hop_count: usize,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.cost_us.to_bits() == other.cost_us.to_bits()
            && self.domain == other.domain
            && self.hop_count == other.hop_count
    }
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost_us
            .partial_cmp(&self.cost_us)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.hop_count.cmp(&self.hop_count))
            .then_with(|| other.domain.cmp(&self.domain))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ResourceGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_simulated_provenance(&self) -> bool {
        self.backing_groups
            .iter()
            .any(|b| b.provenance.is_simulated())
            || self
                .compute_nodes
                .iter()
                .any(|c| c.provenance.is_simulated())
            || self.links.iter().any(|l| l.provenance.is_simulated())
    }

    pub fn backing_group(&self, id: BackingGroupId) -> Option<&BackingGroup> {
        self.backing_groups.iter().find(|b| b.id == id)
    }

    pub fn alloc_domain(&self, id: AllocDomainId) -> Option<&AllocDomain> {
        self.alloc_domains.iter().find(|d| d.id == id)
    }

    pub fn compute_node(&self, id: ComputeNodeId) -> Option<&ComputeNode> {
        self.compute_nodes.iter().find(|c| c.id == id)
    }

    pub fn contention_group(&self, id: ContentionGroupId) -> Option<&ContentionGroup> {
        self.contention_groups.iter().find(|g| g.id == id)
    }

    pub fn link(&self, id: LinkId) -> Option<&LinkEdge> {
        self.links.iter().find(|l| l.id == id)
    }

    pub fn validate(&self, allow_simulated: bool) -> Result<(), TopoError> {
        let mut backing_ids = BTreeSet::new();
        for b in &self.backing_groups {
            if !backing_ids.insert(b.id) {
                return Err(TopoError::DuplicateId {
                    kind: "backing_group",
                    id: b.id.0,
                });
            }
            if !allow_simulated && b.provenance.is_simulated() {
                return Err(TopoError::SimulatedRejected(format!(
                    "backing_group '{}'",
                    b.name
                )));
            }
            if b.os_reserved_bytes > b.physical_bytes {
                return Err(TopoError::InvalidCapacity(format!(
                    "backing_group '{}' os_reserved_bytes ({}) > physical_bytes ({})",
                    b.name, b.os_reserved_bytes, b.physical_bytes
                )));
            }
        }

        let mut cg_ids = BTreeSet::new();
        for cg in &self.contention_groups {
            if !cg_ids.insert(cg.id) {
                return Err(TopoError::DuplicateId {
                    kind: "contention_group",
                    id: cg.id.0,
                });
            }
            if !cg.agg_bw_bytes_per_sec.is_finite() || cg.agg_bw_bytes_per_sec <= 0.0 {
                return Err(TopoError::InvalidCapacity(format!(
                    "contention_group '{}' agg_bw_bytes_per_sec must be finite and > 0",
                    cg.name
                )));
            }
        }

        let mut domain_ids = BTreeSet::new();
        for d in &self.alloc_domains {
            if !domain_ids.insert(d.id) {
                return Err(TopoError::DuplicateId {
                    kind: "alloc_domain",
                    id: d.id.0,
                });
            }
            let Some(bg) = self.backing_group(d.backing) else {
                return Err(TopoError::UnknownId {
                    kind: "backing_group",
                    id: d.backing.0,
                });
            };
            if d.alignment_bytes == 0 || !d.alignment_bytes.is_power_of_two() {
                return Err(TopoError::InvalidConfig(format!(
                    "alloc_domain '{}' alignment_bytes ({}) must be a non-zero power of two",
                    d.name, d.alignment_bytes
                )));
            }
            if let Some(cap) = d.domain_cap_bytes
                && cap > bg.physical_bytes
            {
                return Err(TopoError::InvalidCapacity(format!(
                    "alloc_domain '{}' domain_cap_bytes ({cap}) exceeds backing '{}' physical_bytes ({})",
                    d.name, bg.name, bg.physical_bytes
                )));
            }
        }

        let mut compute_ids = BTreeSet::new();
        for c in &self.compute_nodes {
            if !compute_ids.insert(c.id) {
                return Err(TopoError::DuplicateId {
                    kind: "compute_node",
                    id: c.id.0,
                });
            }
            if !allow_simulated && c.provenance.is_simulated() {
                return Err(TopoError::SimulatedRejected(format!(
                    "compute_node '{}'",
                    c.name
                )));
            }
            for &cg in c.contention_groups.iter() {
                if !cg_ids.contains(&cg) {
                    return Err(TopoError::UnknownId {
                        kind: "contention_group",
                        id: cg.0,
                    });
                }
            }
        }

        for a in &self.mapping_aliases {
            if !compute_ids.contains(&a.compute) {
                return Err(TopoError::UnknownId {
                    kind: "compute_node",
                    id: a.compute.0,
                });
            }
            if !domain_ids.contains(&a.domain) {
                return Err(TopoError::UnknownId {
                    kind: "alloc_domain",
                    id: a.domain.0,
                });
            }
            if !a.effective_bw_bytes_per_sec.is_finite() || a.effective_bw_bytes_per_sec <= 0.0 {
                return Err(TopoError::InvalidConfig(
                    "mapping_alias effective_bw_bytes_per_sec must be finite and > 0".into(),
                ));
            }
        }

        let mut link_ids = BTreeSet::new();
        for l in &self.links {
            if !link_ids.insert(l.id) {
                return Err(TopoError::DuplicateId {
                    kind: "link",
                    id: l.id.0,
                });
            }
            if !allow_simulated && l.provenance.is_simulated() {
                return Err(TopoError::SimulatedRejected(format!("link '{}'", l.name)));
            }
            if !domain_ids.contains(&l.src) {
                return Err(TopoError::UnknownId {
                    kind: "alloc_domain",
                    id: l.src.0,
                });
            }
            if !domain_ids.contains(&l.dst) {
                return Err(TopoError::UnknownId {
                    kind: "alloc_domain",
                    id: l.dst.0,
                });
            }
            if !l.eff_bw_bytes_per_sec.is_finite() || l.eff_bw_bytes_per_sec <= 0.0 {
                return Err(TopoError::InvalidConfig(format!(
                    "link '{}' eff_bw_bytes_per_sec must be finite and > 0",
                    l.name
                )));
            }
            for &cg in l.contention_groups.iter() {
                if !cg_ids.contains(&cg) {
                    return Err(TopoError::UnknownId {
                        kind: "contention_group",
                        id: cg.0,
                    });
                }
            }
        }
        Ok(())
    }

    /// Total physical bytes across unique [`BackingGroup`]s (never double-counting aliases).
    pub fn deduplicated_physical_bytes(&self) -> u64 {
        self.backing_groups
            .iter()
            .fold(0u64, |acc, b| acc.saturating_add(b.physical_bytes))
    }

    /// Total usable volatile bytes across unique volatile [`BackingGroup`]s.
    pub fn deduplicated_usable_volatile_bytes(&self) -> u64 {
        self.backing_groups
            .iter()
            .filter(|b| b.kind.is_volatile())
            .fold(0u64, |acc, b| acc.saturating_add(b.usable_bytes()))
    }

    /// Returns true when every volatile [`AllocDomain`] mapped to a compute node resolves
    /// to the exact same [`BackingGroupId`], enabling the `UmaDirectPlan` zero-copy fast path.
    pub fn is_single_backing_uma(&self) -> bool {
        if self.compute_nodes.is_empty() {
            return false;
        }
        let mut backing: Option<BackingGroupId> = None;
        for alias in &self.mapping_aliases {
            let Some(dom) = self.alloc_domain(alias.domain) else {
                continue;
            };
            let Some(bg) = self.backing_group(dom.backing) else {
                continue;
            };
            if !bg.kind.is_volatile() {
                continue;
            }
            match backing {
                None => backing = Some(bg.id),
                Some(prev) if prev != bg.id => return false,
                Some(_) => {}
            }
        }
        backing.is_some()
    }

    pub fn shares_backing(&self, a: AllocDomainId, b: AllocDomainId) -> bool {
        match (self.alloc_domain(a), self.alloc_domain(b)) {
            (Some(da), Some(db)) => da.backing == db.backing,
            _ => false,
        }
    }

    pub fn domains_for_compute(&self, node: ComputeNodeId) -> Vec<&MappingAlias> {
        self.mapping_aliases
            .iter()
            .filter(|a| a.compute == node)
            .collect()
    }

    pub fn alias_coherence(&self, a: AllocDomainId, b: AllocDomainId) -> Option<CoherenceMode> {
        if a == b {
            return Some(CoherenceMode::HardwareCoherent);
        }
        if !self.shares_backing(a, b) {
            return None;
        }
        self.links
            .iter()
            .find(|l| l.verified && l.src == a && l.dst == b && l.mechanism.is_zero_copy())
            .map(|l| l.coherence)
            .or_else(|| {
                let a_coh = self
                    .mapping_aliases
                    .iter()
                    .filter(|m| m.domain == a)
                    .any(|m| m.coherence.allows_zero_copy_alias());
                let b_coh = self
                    .mapping_aliases
                    .iter()
                    .filter(|m| m.domain == b)
                    .any(|m| m.coherence.allows_zero_copy_alias());
                if a_coh && b_coh {
                    Some(CoherenceMode::HardwareCoherent)
                } else {
                    None
                }
            })
    }

    /// Find the lowest-latency verified transfer route for `bytes` between `src` and `dst`.
    ///
    /// Aliased domains sharing one [`BackingGroup`] with zero-copy coherence resolve to a
    /// zero-copy route (0 bytes copied). Unverified links are strictly ignored.
    pub fn best_route(
        &self,
        src: AllocDomainId,
        dst: AllocDomainId,
        bytes: u64,
    ) -> Option<TransferRoute> {
        self.alloc_domain(src)?;
        self.alloc_domain(dst)?;

        if src == dst {
            return Some(TransferRoute {
                hops: Vec::new(),
                is_zero_copy_alias: true,
                estimated_latency_us: 0.0,
                bottleneck_bw_bytes_per_sec: f64::INFINITY,
            });
        }

        if self.shares_backing(src, dst) {
            if let Some(edge) = self
                .links
                .iter()
                .find(|l| l.verified && l.src == src && l.dst == dst && l.mechanism.is_zero_copy())
            {
                return Some(TransferRoute {
                    hops: vec![edge.id],
                    is_zero_copy_alias: true,
                    estimated_latency_us: edge.fixed_latency_us,
                    bottleneck_bw_bytes_per_sec: edge.eff_bw_bytes_per_sec,
                });
            }
            if self
                .alias_coherence(src, dst)
                .is_some_and(CoherenceMode::allows_zero_copy_alias)
            {
                let bw = self
                    .mapping_aliases
                    .iter()
                    .filter(|m| m.domain == src || m.domain == dst)
                    .map(|m| m.effective_bw_bytes_per_sec)
                    .fold(f64::INFINITY, f64::min);
                return Some(TransferRoute {
                    hops: Vec::new(),
                    is_zero_copy_alias: true,
                    estimated_latency_us: 0.0,
                    bottleneck_bw_bytes_per_sec: bw,
                });
            }
        }

        let mut dist: BTreeMap<AllocDomainId, f64> = BTreeMap::new();
        let mut prev: BTreeMap<AllocDomainId, (AllocDomainId, &LinkEdge)> = BTreeMap::new();
        let mut heap = BinaryHeap::new();

        dist.insert(src, 0.0);
        heap.push(HeapState {
            cost_us: 0.0,
            domain: src,
            hop_count: 0,
        });

        while let Some(state) = heap.pop() {
            if state.domain == dst {
                break;
            }
            let best_known = dist.get(&state.domain).copied().unwrap_or(f64::INFINITY);
            if state.cost_us > best_known + 1e-12 {
                continue;
            }
            for edge in &self.links {
                if !edge.verified || edge.src != state.domain {
                    continue;
                }
                if state.hop_count > 0 && !edge.supports_multi_hop {
                    continue;
                }
                if state.hop_count == 0 && edge.dst != dst && !edge.supports_multi_hop {
                    continue;
                }
                let xfer_us = if edge.mechanism.is_zero_copy() || bytes == 0 {
                    edge.fixed_latency_us
                } else {
                    edge.fixed_latency_us + (bytes as f64 / edge.eff_bw_bytes_per_sec) * 1.0e6
                };
                let next_cost = state.cost_us + xfer_us;
                let known = dist.get(&edge.dst).copied().unwrap_or(f64::INFINITY);
                if next_cost + 1e-12 < known {
                    dist.insert(edge.dst, next_cost);
                    prev.insert(edge.dst, (state.domain, edge));
                    heap.push(HeapState {
                        cost_us: next_cost,
                        domain: edge.dst,
                        hop_count: state.hop_count + 1,
                    });
                }
            }
        }

        let total_latency_us = *dist.get(&dst)?;
        let mut hops = Vec::new();
        let mut bottleneck = f64::INFINITY;
        let mut all_zero_copy = true;
        let mut cur = dst;
        while cur != src {
            let &(parent, edge) = prev.get(&cur)?;
            hops.push(edge.id);
            bottleneck = bottleneck.min(edge.eff_bw_bytes_per_sec);
            if !edge.mechanism.is_zero_copy() {
                all_zero_copy = false;
            }
            cur = parent;
        }
        hops.reverse();
        Some(TransferRoute {
            hops,
            is_zero_copy_alias: all_zero_copy,
            estimated_latency_us: total_latency_us,
            bottleneck_bw_bytes_per_sec: bottleneck,
        })
    }
}
