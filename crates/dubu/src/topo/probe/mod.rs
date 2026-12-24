pub mod linux;
pub mod macos;
pub mod smbios;
pub mod windows;

pub use linux::{CgroupV2Raw, HmatAccessInfo};
pub use smbios::{ChannelSummary, DimmRecord, FlexModeTopology, parse_smbios_type17};

use crate::topo::model::ResourceGraph;

/// Query total physical host RAM via OS APIs, falling back to 16 GiB.
pub fn detect_system_ram_bytes() -> u64 {
    #[cfg(target_os = "windows")]
    if let Some((total, _)) = windows::query_memory_status() {
        return total;
    }
    #[cfg(target_os = "linux")]
    if let (Some(total), _) = linux::detect_meminfo_pair() {
        return total;
    }
    #[cfg(target_os = "macos")]
    if let Some(total) = macos::detect_total_mem_bytes() {
        return total;
    }
    16u64 * 1024 * 1024 * 1024
}

/// Query currently available (free/reclaimable) host RAM when supported by the OS.
pub fn detect_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        windows::query_memory_status().map(|(_, avail)| avail)
    }
    #[cfg(target_os = "linux")]
    {
        linux::detect_meminfo_pair().1
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

/// Discover a validated physical host [`ResourceGraph`] using platform OS APIs.
///
/// Advertised fast paths (`io_uring_cmd`, GDS, P2P DMA, USB4-RDMA) remain `verified: false`
/// until runtime I/O probes confirm them.
pub fn discover_host_graph() -> ResourceGraph {
    #[cfg(target_os = "linux")]
    {
        linux::discover_graph()
    }
    #[cfg(target_os = "windows")]
    {
        windows::discover_graph()
    }
    #[cfg(target_os = "macos")]
    {
        macos::discover_graph()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        fallback_graph()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn fallback_graph() -> ResourceGraph {
    use crate::topo::ids::{AllocDomainId, BackingGroupId, ComputeNodeId, InlineContentionGroups};
    use crate::topo::model::{
        AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
        MappingAlias, ProvenanceTag,
    };
    let bg = BackingGroupId(0);
    let dom = AllocDomainId(0);
    let cpu = ComputeNodeId(0);
    let phys = 16u64 * 1024 * 1024 * 1024;
    ResourceGraph {
        backing_groups: vec![BackingGroup {
            id: bg,
            name: "host_ram".to_owned(),
            kind: BackingKind::DdrNuma,
            physical_bytes: phys,
            os_reserved_bytes: phys / 10,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: Some(phys),
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::OsDiscovery {
                source: "portable-fallback".to_owned(),
            },
        }],
        alloc_domains: vec![AllocDomain {
            id: dom,
            name: "host_ram".to_owned(),
            backing: bg,
            alignment_bytes: 4096,
            domain_cap_bytes: None,
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: 0,
        }],
        compute_nodes: vec![ComputeNode {
            id: cpu,
            name: "cpu".to_owned(),
            kind: ComputeKind::Cpu,
            effective_tflops_fp16: 1.0,
            effective_tops_int8: 2.0,
            dispatch_overhead_us: 10.0,
            max_power_watts: None,
            contention_groups: InlineContentionGroups::new(),
            provenance: ProvenanceTag::OsDiscovery {
                source: "portable-fallback".to_owned(),
            },
        }],
        mapping_aliases: vec![MappingAlias {
            compute: cpu,
            domain: dom,
            coherence: CoherenceMode::HardwareCoherent,
            effective_bw_bytes_per_sec: 50_000_000_000.0,
            fixed_latency_us: 0.2,
        }],
        links: Vec::new(),
        contention_groups: Vec::new(),
    }
}
