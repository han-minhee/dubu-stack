#[cfg(target_os = "macos")]
pub(super) fn detect_total_mem_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> core::ffi::c_int;
    }

    let mut memsize: u64 = 0;
    let mut size = core::mem::size_of::<u64>();
    // SAFETY: `c"hw.memsize"` is NUL-terminated and `memsize` is a writable `u64`.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut memsize).cast(),
            &raw mut size,
            core::ptr::null(),
            0,
        )
    };
    (rc == 0 && size == core::mem::size_of::<u64>() && memsize > 0).then_some(memsize)
}

#[cfg(target_os = "macos")]
pub(super) fn discover_graph() -> crate::topo::model::ResourceGraph {
    use crate::topo::ids::{
        AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups,
        LinkId,
    };
    use crate::topo::model::{
        AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
        ContentionGroup, ContentionKind, LinkEdge, MappingAlias, ProvenanceTag, ResourceGraph,
        TransferMechanism,
    };

    let total = detect_total_mem_bytes().unwrap_or(16u64 << 30);
    let reserve = (total / 10).clamp(4u64 << 30, 16u64 << 30);

    let bg = BackingGroupId(0);
    let host_dom = AllocDomainId(0);
    let metal_dom = AllocDomainId(1);
    let cg = ContentionGroupId(0);
    let bw = 150_000_000_000.0;

    ResourceGraph {
        backing_groups: vec![BackingGroup {
            id: bg,
            name: "apple_unified_memory".to_owned(),
            kind: BackingKind::LpddrUma,
            physical_bytes: total,
            os_reserved_bytes: reserve,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: Some(total),
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::OsDiscovery {
                source: "macos_sysctl_hw_memsize".to_owned(),
            },
        }],
        alloc_domains: vec![
            AllocDomain {
                id: host_dom,
                name: "host_ram".to_owned(),
                backing: bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            },
            AllocDomain {
                id: metal_dom,
                name: "metal_shared".to_owned(),
                backing: bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            },
        ],
        compute_nodes: vec![
            ComputeNode {
                id: ComputeNodeId(0),
                name: "apple_cpu".to_owned(),
                kind: ComputeKind::Cpu,
                effective_tflops_fp16: 2.0,
                effective_tops_int8: 4.0,
                dispatch_overhead_us: 10.0,
                max_power_watts: None,
                contention_groups: InlineContentionGroups::from([cg]),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "macos_sysctl".to_owned(),
                },
            },
            ComputeNode {
                id: ComputeNodeId(1),
                name: "apple_gpu".to_owned(),
                kind: ComputeKind::IntegratedGpu,
                effective_tflops_fp16: 14.0,
                effective_tops_int8: 28.0,
                dispatch_overhead_us: 200.0,
                max_power_watts: None,
                contention_groups: InlineContentionGroups::from([cg]),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "macos_sysctl".to_owned(),
                },
            },
        ],
        mapping_aliases: vec![
            MappingAlias {
                compute: ComputeNodeId(0),
                domain: host_dom,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: bw,
                fixed_latency_us: 0.1,
            },
            MappingAlias {
                compute: ComputeNodeId(1),
                domain: metal_dom,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: bw,
                fixed_latency_us: 0.2,
            },
        ],
        links: vec![LinkEdge {
            id: LinkId(0),
            name: "cpu_to_metal_uma".to_owned(),
            src: host_dom,
            dst: metal_dom,
            mechanism: TransferMechanism::ZeroCopyView,
            coherence: CoherenceMode::HardwareCoherent,
            eff_bw_bytes_per_sec: bw,
            fixed_latency_us: 0.1,
            min_efficient_bytes: 64,
            max_queue_depth: 64,
            contention_groups: InlineContentionGroups::from([cg]),
            supports_multi_hop: true,
            verified: true,
            provenance: ProvenanceTag::OsDiscovery {
                source: "macos_sysctl".to_owned(),
            },
        }],
        contention_groups: vec![ContentionGroup {
            id: cg,
            name: "apple_mem_fabric".to_owned(),
            kind: ContentionKind::MemController,
            agg_bw_bytes_per_sec: bw,
            max_power_watts: None,
            active_load_ewma: 0.0,
        }],
    }
}
