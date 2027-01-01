//! Topology-aware physical resource graph, alias deduplication, contention hyperedges,
//! TOML schema parsing, and layered OS capability discovery.

pub mod ids;
pub mod model;
pub mod presets;
pub mod probe;
pub mod toml_schema;

pub use ids::{
    AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups, LinkId,
};
pub use model::{
    AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
    ContentionGroup, ContentionKind, LinkEdge, MappingAlias, ProvenanceTag, ResourceGraph,
    TopoError, TransferMechanism, TransferRoute,
};
pub use presets::{h100_cxl_nvme, rtx5090_ddr5, strix_halo_128gb};
pub use probe::{
    CgroupV2Raw, ChannelSummary, DimmRecord, FlexModeTopology, HmatAccessInfo,
    detect_available_ram_bytes, detect_system_ram_bytes, discover_host_graph,
    discover_host_graph_with_npu, parse_smbios_type17, register_npu_probe,
};
pub use toml_schema::{TopologyFileConfig, TopologyPolicies, parse_topology_toml};

#[cfg(test)]
mod tests;
