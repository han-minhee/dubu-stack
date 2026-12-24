use crate::topo::ids::{
    AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups, LinkId,
};
use crate::topo::model::{
    AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
    ContentionGroup, ContentionKind, LinkEdge, MappingAlias, ProvenanceTag, ResourceGraph,
    TransferMechanism,
};

const GIB: u64 = 1024 * 1024 * 1024;
const GB_DEC: f64 = 1_000_000_000.0;

/// AMD Strix Halo 128 GiB LPDDR5X UMA + Radeon 8060S iGPU + XDNA 2 NPU + PCIe Gen5 NVMe.
pub fn strix_halo_128gb(provenance: ProvenanceTag) -> ResourceGraph {
    let uma_bg = BackingGroupId(0);
    let nvme_bg = BackingGroupId(1);

    let host_ram = AllocDomainId(0);
    let igpu_gtt = AllocDomainId(1);
    let npu_dma = AllocDomainId(2);
    let nvme_kv = AllocDomainId(3);

    let soc_mem = ContentionGroupId(0);
    let nvme_ctrl = ContentionGroupId(1);

    let cpu = ComputeNodeId(0);
    let igpu = ComputeNodeId(1);
    let npu = ComputeNodeId(2);

    let mem_bw = 215.0 * GB_DEC;
    let nvme_bw = 12.0 * GB_DEC;

    ResourceGraph {
        backing_groups: vec![
            BackingGroup {
                id: uma_bg,
                name: "uma_lpddr5x".to_owned(),
                kind: BackingKind::LpddrUma,
                physical_bytes: 128 * GIB,
                os_reserved_bytes: 12 * GIB,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: false,
                fast_interleaved_bytes: Some(128 * GIB),
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: nvme_bg,
                name: "nvme_gen5_0".to_owned(),
                kind: BackingKind::Nvme,
                physical_bytes: 2_000_000_000_000,
                os_reserved_bytes: 200_000_000_000,
                endurance_budget_bytes_per_day: Some(300_000_000_000),
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
        ],
        alloc_domains: vec![
            AllocDomain {
                id: host_ram,
                name: "host_ram".to_owned(),
                backing: uma_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            },
            AllocDomain {
                id: igpu_gtt,
                name: "igpu_gtt".to_owned(),
                backing: uma_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: Some(96 * GIB),
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 1,
            },
            AllocDomain {
                id: npu_dma,
                name: "npu_dma".to_owned(),
                backing: uma_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: Some(32 * GIB),
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 2,
            },
            AllocDomain {
                id: nvme_kv,
                name: "nvme_kv_direct".to_owned(),
                backing: nvme_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: false,
                direct_io_capable: true,
                supports_inline_bypass: true,
                virtual_addr_space: 3,
            },
        ],
        compute_nodes: vec![
            ComputeNode {
                id: cpu,
                name: "zen5_cpu".to_owned(),
                kind: ComputeKind::Cpu,
                effective_tflops_fp16: 2.0,
                effective_tops_int8: 4.0,
                dispatch_overhead_us: 10.0,
                max_power_watts: Some(85.0),
                contention_groups: InlineContentionGroups::from([soc_mem]),
                provenance: provenance.clone(),
            },
            ComputeNode {
                id: igpu,
                name: "radeon_8060s".to_owned(),
                kind: ComputeKind::IntegratedGpu,
                effective_tflops_fp16: 30.0,
                effective_tops_int8: 40.0,
                dispatch_overhead_us: 300.0,
                max_power_watts: Some(80.0),
                contention_groups: InlineContentionGroups::from([soc_mem]),
                provenance: provenance.clone(),
            },
            ComputeNode {
                id: npu,
                name: "xdna2_npu".to_owned(),
                kind: ComputeKind::Npu,
                effective_tflops_fp16: 12.0,
                effective_tops_int8: 35.0,
                dispatch_overhead_us: 2000.0,
                max_power_watts: Some(15.0),
                contention_groups: InlineContentionGroups::from([soc_mem]),
                provenance: provenance.clone(),
            },
        ],
        mapping_aliases: vec![
            MappingAlias {
                compute: cpu,
                domain: host_ram,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.1,
            },
            MappingAlias {
                compute: igpu,
                domain: igpu_gtt,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.2,
            },
            MappingAlias {
                compute: npu,
                domain: npu_dma,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.5,
            },
        ],
        links: vec![
            LinkEdge {
                id: LinkId(0),
                name: "cpu_to_igpu_uma".to_owned(),
                src: host_ram,
                dst: igpu_gtt,
                mechanism: TransferMechanism::ZeroCopyView,
                coherence: CoherenceMode::HardwareCoherent,
                eff_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.2,
                min_efficient_bytes: 64,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([soc_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(1),
                name: "igpu_to_cpu_uma".to_owned(),
                src: igpu_gtt,
                dst: host_ram,
                mechanism: TransferMechanism::ZeroCopyView,
                coherence: CoherenceMode::HardwareCoherent,
                eff_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.2,
                min_efficient_bytes: 64,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([soc_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(2),
                name: "cpu_to_npu_uma".to_owned(),
                src: host_ram,
                dst: npu_dma,
                mechanism: TransferMechanism::ZeroCopyView,
                coherence: CoherenceMode::HardwareCoherent,
                eff_bw_bytes_per_sec: mem_bw,
                fixed_latency_us: 0.4,
                min_efficient_bytes: 64,
                max_queue_depth: 32,
                contention_groups: InlineContentionGroups::from([soc_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(3),
                name: "nvme_to_host_direct".to_owned(),
                src: nvme_kv,
                dst: host_ram,
                mechanism: TransferMechanism::IoUringCmd,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: nvme_bw,
                fixed_latency_us: 65.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([nvme_ctrl, soc_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(4),
                name: "host_to_nvme_direct".to_owned(),
                src: host_ram,
                dst: nvme_kv,
                mechanism: TransferMechanism::IoUringCmd,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: nvme_bw,
                fixed_latency_us: 65.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([nvme_ctrl, soc_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance,
            },
        ],
        contention_groups: vec![
            ContentionGroup {
                id: soc_mem,
                name: "soc_mem_ctrl".to_owned(),
                kind: ContentionKind::MemController,
                agg_bw_bytes_per_sec: mem_bw,
                max_power_watts: Some(120.0),
                active_load_ewma: 0.0,
            },
            ContentionGroup {
                id: nvme_ctrl,
                name: "nvme_ctrl_0".to_owned(),
                kind: ContentionKind::NvmeCtrl,
                agg_bw_bytes_per_sec: nvme_bw,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
        ],
    }
}

/// Discrete RTX 5090 (32 GiB GDDR7) + host DDR5 (desktop 2-ch or server 12-ch AMX) + PCIe Gen5 x16 + NVMe.
pub fn rtx5090_ddr5(server_12ch: bool, provenance: ProvenanceTag) -> ResourceGraph {
    let vram_bg = BackingGroupId(0);
    let ram_bg = BackingGroupId(1);
    let nvme_bg = BackingGroupId(2);

    let vram = AllocDomainId(0);
    let host_ram = AllocDomainId(1);
    let nvme = AllocDomainId(2);

    let pcie = ContentionGroupId(0);
    let host_mem = ContentionGroupId(1);
    let nvme_ctrl = ContentionGroupId(2);

    let (ram_bytes, ram_bw, cpu_q4_tops, cpu_fp16_tf) = if server_12ch {
        (512 * GIB, 380.0 * GB_DEC, 40.0, 20.0)
    } else {
        (64 * GIB, 72.0 * GB_DEC, 6.0, 1.5)
    };
    let pcie_bw = 52.0 * GB_DEC;
    let nvme_bw = 12.0 * GB_DEC;

    ResourceGraph {
        backing_groups: vec![
            BackingGroup {
                id: vram_bg,
                name: "rtx5090_gddr7".to_owned(),
                kind: BackingKind::Gddr,
                physical_bytes: 32 * GIB,
                os_reserved_bytes: 2 * GIB,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: ram_bg,
                name: if server_12ch {
                    "ddr5_12ch_host".to_owned()
                } else {
                    "ddr5_2ch_host".to_owned()
                },
                kind: BackingKind::DdrNuma,
                physical_bytes: ram_bytes,
                os_reserved_bytes: 8 * GIB,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: Some(ram_bytes),
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: nvme_bg,
                name: "nvme_gen5_0".to_owned(),
                kind: BackingKind::Nvme,
                physical_bytes: 4_000_000_000_000,
                os_reserved_bytes: 200_000_000_000,
                endurance_budget_bytes_per_day: Some(600_000_000_000),
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
        ],
        alloc_domains: vec![
            AllocDomain {
                id: vram,
                name: "cuda_vram".to_owned(),
                backing: vram_bg,
                alignment_bytes: 256,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 1,
            },
            AllocDomain {
                id: host_ram,
                name: "host_ddr5".to_owned(),
                backing: ram_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            },
            AllocDomain {
                id: nvme,
                name: "nvme_direct".to_owned(),
                backing: nvme_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: false,
                direct_io_capable: true,
                supports_inline_bypass: true,
                virtual_addr_space: 2,
            },
        ],
        compute_nodes: vec![
            ComputeNode {
                id: ComputeNodeId(0),
                name: "rtx5090".to_owned(),
                kind: ComputeKind::DiscreteGpu,
                effective_tflops_fp16: 290.0,
                effective_tops_int8: 580.0,
                dispatch_overhead_us: 15.0,
                max_power_watts: Some(575.0),
                contention_groups: InlineContentionGroups::from([pcie]),
                provenance: provenance.clone(),
            },
            ComputeNode {
                id: ComputeNodeId(1),
                name: if server_12ch {
                    "host_cpu_amx".to_owned()
                } else {
                    "host_cpu_2ch".to_owned()
                },
                kind: ComputeKind::Cpu,
                effective_tflops_fp16: cpu_fp16_tf,
                effective_tops_int8: cpu_q4_tops,
                dispatch_overhead_us: 5.0,
                max_power_watts: Some(250.0),
                contention_groups: InlineContentionGroups::from([host_mem]),
                provenance: provenance.clone(),
            },
        ],
        mapping_aliases: vec![
            MappingAlias {
                compute: ComputeNodeId(0),
                domain: vram,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: 1_790.0 * GB_DEC,
                fixed_latency_us: 0.3,
            },
            MappingAlias {
                compute: ComputeNodeId(1),
                domain: host_ram,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: ram_bw,
                fixed_latency_us: 0.1,
            },
        ],
        links: vec![
            LinkEdge {
                id: LinkId(0),
                name: "h2d_pcie_gen5".to_owned(),
                src: host_ram,
                dst: vram,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: pcie_bw,
                fixed_latency_us: 15.0,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([pcie, host_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(1),
                name: "d2h_pcie_gen5".to_owned(),
                src: vram,
                dst: host_ram,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: pcie_bw,
                fixed_latency_us: 15.0,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([pcie, host_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(2),
                name: "nvme_to_host".to_owned(),
                src: nvme,
                dst: host_ram,
                mechanism: TransferMechanism::IoUringCmd,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: nvme_bw,
                fixed_latency_us: 65.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([nvme_ctrl, host_mem]),
                supports_multi_hop: true,
                verified: true,
                provenance,
            },
        ],
        contention_groups: vec![
            ContentionGroup {
                id: pcie,
                name: "pcie_gen5_root".to_owned(),
                kind: ContentionKind::PcieRoot,
                agg_bw_bytes_per_sec: pcie_bw,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
            ContentionGroup {
                id: host_mem,
                name: "host_ddr5_ctrl".to_owned(),
                kind: ContentionKind::MemController,
                agg_bw_bytes_per_sec: ram_bw,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
            ContentionGroup {
                id: nvme_ctrl,
                name: "nvme_ctrl_0".to_owned(),
                kind: ContentionKind::NvmeCtrl,
                agg_bw_bytes_per_sec: nvme_bw,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
        ],
    }
}

/// Server H100 SXM5 (80 GiB HBM3) + local DDR5 + CXL Type-3 pool + Gen5 NVMe + slow SATA/random tier.
pub fn h100_cxl_nvme(provenance: ProvenanceTag) -> ResourceGraph {
    let hbm_bg = BackingGroupId(0);
    let ddr_bg = BackingGroupId(1);
    let cxl_bg = BackingGroupId(2);
    let nvme_bg = BackingGroupId(3);
    let sata_bg = BackingGroupId(4);

    let hbm = AllocDomainId(0);
    let ddr = AllocDomainId(1);
    let cxl = AllocDomainId(2);
    let nvme = AllocDomainId(3);
    let sata = AllocDomainId(4);

    let pcie = ContentionGroupId(0);
    let cxl_cg = ContentionGroupId(1);
    let nvme_cg = ContentionGroupId(2);

    ResourceGraph {
        backing_groups: vec![
            BackingGroup {
                id: hbm_bg,
                name: "h100_hbm3".to_owned(),
                kind: BackingKind::Hbm,
                physical_bytes: 80 * GIB,
                os_reserved_bytes: 4 * GIB,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: ddr_bg,
                name: "local_ddr5".to_owned(),
                kind: BackingKind::DdrNuma,
                physical_bytes: 512 * GIB,
                os_reserved_bytes: 16 * GIB,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: Some(512 * GIB),
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: cxl_bg,
                name: "cxl_type3_pool".to_owned(),
                kind: BackingKind::CxlType3,
                physical_bytes: 512 * GIB,
                os_reserved_bytes: 0,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: nvme_bg,
                name: "nvme_gen5_seq".to_owned(),
                kind: BackingKind::Nvme,
                physical_bytes: 4_000_000_000_000,
                os_reserved_bytes: 200_000_000_000,
                endurance_budget_bytes_per_day: Some(1_000_000_000_000),
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
            BackingGroup {
                id: sata_bg,
                name: "sata_random_tier".to_owned(),
                kind: BackingKind::Sata,
                physical_bytes: 4_000_000_000_000,
                os_reserved_bytes: 0,
                endurance_budget_bytes_per_day: Some(200_000_000_000),
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: provenance.clone(),
            },
        ],
        alloc_domains: vec![
            AllocDomain {
                id: hbm,
                name: "h100_vram".to_owned(),
                backing: hbm_bg,
                alignment_bytes: 256,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 1,
            },
            AllocDomain {
                id: ddr,
                name: "local_ddr5".to_owned(),
                backing: ddr_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            },
            AllocDomain {
                id: cxl,
                name: "cxl_dax_node".to_owned(),
                backing: cxl_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: 2,
            },
            AllocDomain {
                id: nvme,
                name: "nvme_seq".to_owned(),
                backing: nvme_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: false,
                direct_io_capable: true,
                supports_inline_bypass: true,
                virtual_addr_space: 3,
            },
            AllocDomain {
                id: sata,
                name: "sata_tier".to_owned(),
                backing: sata_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: false,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 4,
            },
        ],
        compute_nodes: vec![ComputeNode {
            id: ComputeNodeId(0),
            name: "h100_sxm5".to_owned(),
            kind: ComputeKind::DiscreteGpu,
            effective_tflops_fp16: 600.0,
            effective_tops_int8: 1200.0,
            dispatch_overhead_us: 10.0,
            max_power_watts: Some(700.0),
            contention_groups: InlineContentionGroups::from([pcie]),
            provenance: provenance.clone(),
        }],
        mapping_aliases: vec![MappingAlias {
            compute: ComputeNodeId(0),
            domain: hbm,
            coherence: CoherenceMode::HardwareCoherent,
            effective_bw_bytes_per_sec: 3_350.0 * GB_DEC,
            fixed_latency_us: 0.3,
        }],
        links: vec![
            LinkEdge {
                id: LinkId(0),
                name: "ddr_to_hbm".to_owned(),
                src: ddr,
                dst: hbm,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 52.0 * GB_DEC,
                fixed_latency_us: 10.0,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([pcie]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(1),
                name: "cxl_to_hbm".to_owned(),
                src: cxl,
                dst: hbm,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 30.0 * GB_DEC,
                fixed_latency_us: 0.3,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([cxl_cg, pcie]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(2),
                name: "nvme_to_hbm_seq".to_owned(),
                src: nvme,
                dst: hbm,
                mechanism: TransferMechanism::IoUringCmd,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 12.0 * GB_DEC,
                fixed_latency_us: 65.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([nvme_cg, pcie]),
                supports_multi_hop: true,
                verified: true,
                provenance: provenance.clone(),
            },
            LinkEdge {
                id: LinkId(3),
                name: "sata_to_hbm".to_owned(),
                src: sata,
                dst: hbm,
                mechanism: TransferMechanism::IoUringFixed,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 0.5 * GB_DEC,
                fixed_latency_us: 200.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 32,
                contention_groups: InlineContentionGroups::from([pcie]),
                supports_multi_hop: true,
                verified: true,
                provenance,
            },
        ],
        contention_groups: vec![
            ContentionGroup {
                id: pcie,
                name: "pcie_gen5_root".to_owned(),
                kind: ContentionKind::PcieRoot,
                agg_bw_bytes_per_sec: 52.0 * GB_DEC,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
            ContentionGroup {
                id: cxl_cg,
                name: "cxl_fabric".to_owned(),
                kind: ContentionKind::PcieRoot,
                agg_bw_bytes_per_sec: 30.0 * GB_DEC,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
            ContentionGroup {
                id: nvme_cg,
                name: "nvme_ctrl_0".to_owned(),
                kind: ContentionKind::NvmeCtrl,
                agg_bw_bytes_per_sec: 12.0 * GB_DEC,
                max_power_watts: None,
                active_load_ewma: 0.0,
            },
        ],
    }
}
