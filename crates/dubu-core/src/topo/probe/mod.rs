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

static NPU_PROBE_HOOK: std::sync::OnceLock<fn() -> crate::core::NpuCapability> =
    std::sync::OnceLock::new();

/// Register a runtime NPU probe hook (called by `dubu-npu`) so host topology discovery
/// includes on-die NPUs without introducing a downward dependency from `dubu-core` to `dubu-npu`.
pub fn register_npu_probe(hook: fn() -> crate::core::NpuCapability) {
    let _ = NPU_PROBE_HOOK.set(hook);
}

/// Discover a validated physical host [`ResourceGraph`] using platform OS APIs.
///
/// Advertised fast paths (`io_uring_cmd`, GDS, P2P DMA, USB4-RDMA) remain `verified: false`
/// until runtime I/O probes confirm them.
pub fn discover_host_graph() -> ResourceGraph {
    let cap = NPU_PROBE_HOOK.get().map(|f| f());
    discover_host_graph_with_npu(cap.as_ref())
}

/// Discover a validated physical host [`ResourceGraph`] enriched with an explicit NPU capability.
pub fn discover_host_graph_with_npu(npu_cap: Option<&crate::core::NpuCapability>) -> ResourceGraph {
    let mut graph = {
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
    };
    enrich_host_power_and_npu(&mut graph, npu_cap);
    graph
}

/// Populate default power envelopes, a shared `PackageTdp` contention group on UMA hosts,
/// and any live-probed on-die `ComputeKind::Npu` node into `graph`.
fn enrich_host_power_and_npu(
    graph: &mut ResourceGraph,
    npu_cap: Option<&crate::core::NpuCapability>,
) {
    use crate::core::NpuVendor;
    use crate::topo::ids::{
        AllocDomainId, ComputeNodeId, ContentionGroupId, InlineContentionGroups,
    };
    use crate::topo::model::{
        CoherenceMode, ComputeKind, ComputeNode, ContentionGroup, ContentionKind, MappingAlias,
        ProvenanceTag,
    };

    let power_snap = crate::core::host::sample_power_telemetry();
    let is_uma = graph
        .backing_groups
        .first()
        .is_some_and(|b| b.kind == crate::topo::model::BackingKind::LpddrUma);
    let npu_vendor = npu_cap.map_or(NpuVendor::None, |c| c.vendor);

    // Estimate realistic power envelopes when OS discovery left `max_power_watts` unset.
    for node in &mut graph.compute_nodes {
        if node.max_power_watts.is_none() {
            node.max_power_watts = match node.kind {
                ComputeKind::Cpu => Some(power_snap.cpu_watts.map_or(28.0, |w| w.max(15.0)) as f32),
                ComputeKind::IntegratedGpu => {
                    Some(power_snap.gpu_watts.map_or(45.0, |w| w.max(18.0)) as f32)
                }
                ComputeKind::DiscreteGpu => {
                    Some(power_snap.gpu_watts.map_or(150.0, |w| w.max(50.0)) as f32)
                }
                ComputeKind::Npu => Some(power_snap.npu_watts.map_or(10.0, |w| w.max(3.0)) as f32),
                _ => None,
            };
        }
    }

    let tdp_cg_id = if is_uma {
        if let Some(existing) = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::PackageTdp)
        {
            Some(existing.id)
        } else {
            let id = ContentionGroupId(graph.contention_groups.len() as u32);
            let pkg_w = power_snap
                .package_watts
                .map(|w| w.max(35.0) as f32)
                .unwrap_or(match npu_vendor {
                    NpuVendor::AppleAne => 28.0,
                    NpuVendor::QualcommHexagon => 35.0,
                    NpuVendor::IntelNpu => 40.0,
                    NpuVendor::AmdXdna => 65.0,
                    NpuVendor::None => 45.0,
                });
            graph.contention_groups.push(ContentionGroup {
                id,
                name: "soc_package_tdp".to_owned(),
                kind: ContentionKind::PackageTdp,
                agg_bw_bytes_per_sec: graph
                    .contention_groups
                    .iter()
                    .find(|g| g.kind == ContentionKind::MemController)
                    .map_or(100_000_000_000.0, |g| g.agg_bw_bytes_per_sec),
                max_power_watts: Some(pkg_w),
                active_load_ewma: 0.0,
            });
            for node in &mut graph.compute_nodes {
                if matches!(
                    node.kind,
                    ComputeKind::Cpu | ComputeKind::IntegratedGpu | ComputeKind::Npu
                ) && !node.contention_groups.contains(id)
                {
                    let _ = node.contention_groups.push(id);
                }
            }
            Some(id)
        }
    } else {
        None
    };

    // Insert live-probed NPU node if not already present.
    if let Some(npu_cap) = npu_cap
        && npu_cap.available
        && !graph
            .compute_nodes
            .iter()
            .any(|n| n.kind == ComputeKind::Npu)
    {
        let npu_id = ComputeNodeId(graph.compute_nodes.len() as u32);
        let mem_cg = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::MemController)
            .map(|g| g.id);
        let mut cgs = InlineContentionGroups::new();
        if let Some(m) = mem_cg {
            let _ = cgs.push(m);
        }
        if let Some(t) = tdp_cg_id {
            let _ = cgs.push(t);
        }
        let est_watts = match npu_cap.vendor {
            NpuVendor::AppleAne => 4.5,
            NpuVendor::QualcommHexagon => 8.0,
            NpuVendor::IntelNpu => 9.0,
            NpuVendor::AmdXdna => 12.0,
            NpuVendor::None => 10.0,
        };
        let eff_tops = npu_cap.estimated_tops.max(1.0);
        graph.compute_nodes.push(ComputeNode {
            id: npu_id,
            name: npu_cap.device_name.clone(),
            kind: ComputeKind::Npu,
            effective_tflops_fp16: (eff_tops * 0.25).max(0.5),
            effective_tops_int8: eff_tops,
            dispatch_overhead_us: 150.0,
            max_power_watts: Some(power_snap.npu_watts.map_or(est_watts, |w| w.max(2.0)) as f32),
            contention_groups: cgs,
            provenance: ProvenanceTag::OsDiscovery {
                source: format!("npu_probe:{}", npu_cap.arch_id),
            },
        });
        let host_dom = graph
            .alloc_domains
            .first()
            .map_or(AllocDomainId(0), |d| d.id);
        let host_bw = mem_cg
            .and_then(|id| graph.contention_groups.iter().find(|g| g.id == id))
            .map_or(100_000_000_000.0, |g| g.agg_bw_bytes_per_sec);
        graph.mapping_aliases.push(MappingAlias {
            compute: npu_id,
            domain: host_dom,
            coherence: if npu_cap.zero_copy != crate::core::NpuZeroCopyKind::None {
                CoherenceMode::HardwareCoherent
            } else {
                CoherenceMode::NoneExplicitCopyOnly
            },
            effective_bw_bytes_per_sec: host_bw,
            fixed_latency_us: 15.0,
        });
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
