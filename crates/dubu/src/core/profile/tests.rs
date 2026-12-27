use super::*;
use crate::core::memory::MemoryTopology;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn smbios_single_bank_underreport_preserves_builtin_uma_bandwidth() {
    let mut prof = DeviceProfile::for_adreno("Qualcomm Adreno X2-90 GPU", "wgpu", 64, 32768, false);
    let built_in = prof.estimated_bandwidth_gbs;
    let single_bank = MemoryTopology::from_dimms(
        vec![crate::core::memory::DimmInfo {
            device_locator: "DIMM0".into(),
            bank_locator: "BANK 0".into(),
            channel_key: "ch0".into(),
            capacity_bytes: 48 * 1024 * 1024 * 1024,
            speed_mts: 9523,
            data_width_bits: 32,
        }],
        48 * 1024 * 1024 * 1024,
        "windows-smbios-rsmb",
    );
    prof.calibrate_bandwidth_from_topology(&single_bank);
    assert_eq!(prof.estimated_bandwidth_gbs, built_in);

    let explicit = MemoryTopology::from_channels_with_source(
        &[(24 * 1024 * 1024 * 1024, 9523)],
        24 * 1024 * 1024 * 1024,
        "env:DUBU_MEMORY_CHANNELS",
    );
    prof.calibrate_bandwidth_from_topology(&explicit);
    assert_ne!(prof.estimated_bandwidth_gbs, built_in);
}

#[test]
fn size_profile_selection_and_parsing_stay_platform_agnostic() {
    assert_eq!(select_size_profile_name(1, 18), "20gb");
    assert_eq!(select_size_profile_name(1, 20), "20gb");
    assert_eq!(select_size_profile_name(1, 28), "28gb");
    assert_eq!(select_size_profile_name(1, 39), "28gb");
    assert_eq!(select_size_profile_name(1, 42), "42gb");
    assert_eq!(select_size_profile_name(1, 56), "56gb");
    assert_eq!(select_size_profile_name(1, 90), "84gb");
    assert_eq!(select_size_profile_name(1, 118), "100gb");
    assert_eq!(select_size_profile_name(1, 184), "180gb");
    assert_eq!(select_size_profile_name(1, 500), "480gb");
    assert_eq!(select_size_profile_name(2, 118), "200gb-2node");
    assert_eq!(select_size_profile_name(4, 118), "400gb-4node");

    assert_eq!(parse_size_spec_gib("20gb").unwrap(), (20.0, None));
    assert_eq!(parse_size_spec_gib("100GB").unwrap(), (100.0, None));
    assert_eq!(
        parse_size_spec_gib("200gb-2node").unwrap(),
        (100.0, Some(2))
    );
    assert_eq!(
        parse_size_spec_gib("400gb-4node").unwrap(),
        (100.0, Some(4))
    );
    assert!(parse_size_spec_gib("mac-20gb").is_err());
    assert!(parse_size_spec_gib("win-28gb").is_err());
    assert!(parse_size_spec_gib("strix-100gb").is_err());
}

#[test]
fn compute_plan_adapts_kernels_graphs_and_limits_per_platform() {
    let halo =
        DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "rocm-hip", 64, 65536, true);
    let halo_plan = halo.compute_plan_for_os(
        "linux",
        128 * GIB,
        true,
        true,
        false,
        false,
        false,
        100 * GIB,
        None,
    );
    assert_eq!(halo_plan.size_profile, "100gb");
    assert_eq!(halo_plan.decode_kernel_path, DecodeKernelPath::Dp4aRowQuad);
    assert_eq!(halo_plan.prefill_graph_path, PrefillGraphPath::Wmma16x16);
    assert_eq!(
        halo_plan.sync_graph_policy,
        SyncGraphPolicy::EndOfForwardOnly
    );
    assert_eq!(halo_plan.max_safe_prefill_batch, 1536);
    assert_eq!(halo_plan.device_local_heap_cap_bytes, None);

    let m4 = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
    let m4_plan = m4.compute_plan_for_os(
        "macos",
        24 * GIB,
        false,
        false,
        true,
        false,
        false,
        16 * GIB,
        None,
    );
    assert_eq!(m4_plan.size_profile, "20gb");
    assert_eq!(m4_plan.decode_kernel_path, DecodeKernelPath::BitwiseRowQuad);
    assert_eq!(m4_plan.prefill_graph_path, PrefillGraphPath::AppleCmma8x8);
    assert_eq!(
        m4_plan.sync_graph_policy,
        SyncGraphPolicy::PeriodicLayerSync { every_n_layers: 4 }
    );
    assert_eq!(m4_plan.max_safe_prefill_batch, 32);

    let m5 = DeviceProfile::for_apple_silicon("Apple M5 Pro", "metal-native", 32, 32768, true);
    let m5_plan = m5.compute_plan_for_os(
        "macos",
        48 * GIB,
        false,
        false,
        true,
        false,
        true,
        32 * GIB,
        None,
    );
    assert_eq!(
        m5_plan.prefill_graph_path,
        PrefillGraphPath::Metal4CooperativeTensor
    );
    assert_eq!(m5_plan.max_safe_prefill_batch, 128);

    let adreno = DeviceProfile::for_adreno("Qualcomm Adreno X2-90", "wgpu", 64, 32768, false);
    let adreno_plan = adreno.compute_plan_for_os(
        "windows",
        48 * GIB,
        false,
        false,
        false,
        false,
        false,
        GIB,
        None,
    );
    assert_eq!(adreno_plan.size_profile, "42gb");
    assert_eq!(
        adreno_plan.decode_kernel_path,
        DecodeKernelPath::BitwiseRowQuad
    );
    assert_eq!(adreno_plan.prefill_graph_path, PrefillGraphPath::TiledF32);
    assert_eq!(
        adreno_plan.sync_graph_policy,
        SyncGraphPolicy::PeriodicLayerSync { every_n_layers: 16 }
    );
    assert_eq!(adreno_plan.max_safe_prefill_batch, 64);
    assert_eq!(adreno_plan.chunk_tensors_above_bytes, GIB);
    assert!(adreno_plan.device_local_heap_cap_bytes.is_some());
    assert!(adreno_plan.prefer_ssd_offload_tables);
}

#[test]
fn apple_model_size_aware_prefill_batch_tiers_and_override_precedence() {
    let m4 = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
    let m4_plan = m4.compute_plan_for_os(
        "macos",
        24 * GIB,
        false,
        false,
        true,
        false,
        false,
        16 * GIB,
        None,
    );
    assert_eq!(m4_plan.prefill_graph_path, PrefillGraphPath::AppleCmma8x8);
    assert_eq!(m4_plan.max_safe_prefill_batch, 32);

    // Size tiers: <= 6 GiB small-model tier gets 128; 6..16 GiB gap and >= 16 GiB keep 32.
    assert_eq!(m4_plan.prefill_batch_cap(0), 128);
    assert_eq!(m4_plan.prefill_batch_cap(3 * GIB), 128); // Qwen3-4B class (~2.6 GiB)
    assert_eq!(
        m4_plan.prefill_batch_cap(APPLE_SMALL_MODEL_PREFILL_MAX_BYTES),
        128
    );
    assert_eq!(
        m4_plan.prefill_batch_cap(APPLE_SMALL_MODEL_PREFILL_MAX_BYTES + 1),
        32
    );
    assert_eq!(m4_plan.prefill_batch_cap(12 * GIB), 32);
    assert_eq!(
        m4_plan.prefill_batch_cap(APPLE_LARGE_MODEL_PREFILL_MIN_BYTES),
        32
    );
    assert_eq!(m4_plan.prefill_batch_cap(20 * GIB), 32);

    // Default request (128) resolves per model.
    assert_eq!(m4_plan.resolve_prefill_batch(128, 3 * GIB, false), 128);
    assert_eq!(m4_plan.resolve_prefill_batch(128, 20 * GIB, false), 32);
    // Explicit lower requests always win over the larger default.
    assert_eq!(m4_plan.resolve_prefill_batch(32, 3 * GIB, false), 32);
    assert_eq!(m4_plan.resolve_prefill_batch(64, 3 * GIB, false), 64);
    assert_eq!(m4_plan.resolve_prefill_batch(16, 3 * GIB, false), 16);
    // Explicit requests above the model-safe cap clamp to it.
    assert_eq!(m4_plan.resolve_prefill_batch(256, 3 * GIB, false), 128);
    assert_eq!(m4_plan.resolve_prefill_batch(64, 20 * GIB, false), 32);
    assert_eq!(m4_plan.resolve_prefill_batch(64, 12 * GIB, false), 32);
    // DUBU_UNSAFE_MAX_BATCH bypasses every safe cap (including 20 GB models and batch < 1).
    assert_eq!(m4_plan.resolve_prefill_batch(256, 3 * GIB, true), 256);
    assert_eq!(m4_plan.resolve_prefill_batch(64, 20 * GIB, true), 64);
    assert_eq!(m4_plan.resolve_prefill_batch(0, 3 * GIB, true), 1);
    assert_eq!(m4_plan.resolve_prefill_batch(0, 3 * GIB, false), 1);

    // M5+ (48 GiB) already has a 128 platform bound; model size does not change it.
    let m5 = DeviceProfile::for_apple_silicon("Apple M5 Pro", "metal-native", 32, 32768, true);
    let m5_plan = m5.compute_plan_for_os(
        "macos",
        48 * GIB,
        false,
        false,
        true,
        false,
        true,
        32 * GIB,
        None,
    );
    assert_eq!(m5_plan.max_safe_prefill_batch, 128);
    assert_eq!(m5_plan.prefill_batch_cap(3 * GIB), 128);
    assert_eq!(m5_plan.prefill_batch_cap(20 * GIB), 128);
    assert_eq!(m5_plan.resolve_prefill_batch(128, 20 * GIB, false), 128);

    // Other platforms keep their platform-safe bound regardless of weight size.
    let halo =
        DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "rocm-hip", 64, 65536, true);
    let halo_plan = halo.compute_plan_for_os(
        "linux",
        128 * GIB,
        true,
        true,
        false,
        false,
        false,
        100 * GIB,
        None,
    );
    assert_eq!(halo_plan.prefill_batch_cap(3 * GIB), 1536);
    assert_eq!(halo_plan.prefill_batch_cap(20 * GIB), 1536);
    let cpu = DeviceProfile::detect("cpu", "cpu", 1, 16384, false, false);
    let cpu_plan = cpu.compute_plan_for_os(
        "linux",
        24 * GIB,
        false,
        false,
        false,
        false,
        false,
        GIB,
        None,
    );
    assert_eq!(cpu_plan.prefill_graph_path, PrefillGraphPath::TiledF32);
    assert_eq!(cpu_plan.max_safe_prefill_batch, 32);
    assert_eq!(cpu_plan.prefill_batch_cap(3 * GIB), 32);
}

#[test]
fn enrich_resource_graph_dedups_uma_and_splits_discrete_vram() {
    use crate::topo::{
        AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, CoherenceMode,
        ComputeKind, ComputeNode, ComputeNodeId, ContentionGroup, ContentionGroupId,
        ContentionKind, InlineContentionGroups, MappingAlias, ProvenanceTag, ResourceGraph,
        TransferMechanism,
    };

    let base_host = || ResourceGraph {
        backing_groups: vec![BackingGroup {
            id: BackingGroupId(0),
            name: "host_ram".to_owned(),
            kind: BackingKind::DdrNuma,
            physical_bytes: 128 * GIB,
            os_reserved_bytes: 12 * GIB,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: Some(128 * GIB),
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::OsDiscovery {
                source: "test".to_owned(),
            },
        }],
        alloc_domains: vec![AllocDomain {
            id: AllocDomainId(0),
            name: "host_ram".to_owned(),
            backing: BackingGroupId(0),
            alignment_bytes: 4096,
            domain_cap_bytes: None,
            pinned_dma_capable: true,
            direct_io_capable: true,
            supports_inline_bypass: false,
            virtual_addr_space: 0,
        }],
        compute_nodes: vec![ComputeNode {
            id: ComputeNodeId(0),
            name: "cpu".to_owned(),
            kind: ComputeKind::Cpu,
            effective_tflops_fp16: 1.5,
            effective_tops_int8: 4.0,
            dispatch_overhead_us: 10.0,
            max_power_watts: None,
            contention_groups: InlineContentionGroups::from([ContentionGroupId(0)]),
            provenance: ProvenanceTag::OsDiscovery {
                source: "test".to_owned(),
            },
        }],
        mapping_aliases: vec![MappingAlias {
            compute: ComputeNodeId(0),
            domain: AllocDomainId(0),
            coherence: CoherenceMode::HardwareCoherent,
            effective_bw_bytes_per_sec: 100.0e9,
            fixed_latency_us: 0.2,
        }],
        links: Vec::new(),
        contention_groups: vec![ContentionGroup {
            id: ContentionGroupId(0),
            name: "mem_ctrl".to_owned(),
            kind: ContentionKind::MemController,
            agg_bw_bytes_per_sec: 100.0e9,
            max_power_watts: None,
            active_load_ewma: 0.0,
        }],
    };

    // Strix Halo UMA must stay single-backing with identical deduplicated physical capacity.
    let halo =
        DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "rocm-hip", 64, 65536, true);
    let mut uma_graph = base_host();
    let before = uma_graph.deduplicated_physical_bytes();
    let (_gpu, dom) = halo.enrich_resource_graph(&mut uma_graph, 96 * GIB);
    uma_graph.validate(false).unwrap();
    assert!(uma_graph.is_single_backing_uma());
    assert_eq!(uma_graph.backing_groups.len(), 1);
    assert_eq!(uma_graph.deduplicated_physical_bytes(), before);
    assert_eq!(
        uma_graph.alloc_domain(dom).unwrap().backing,
        BackingGroupId(0)
    );
    assert!(
        uma_graph
            .links
            .iter()
            .any(|l| l.mechanism == TransferMechanism::ZeroCopyView && l.dst == dom)
    );

    // RTX 5090 discrete GPU must create a separate GDDR backing pool and a DMA link.
    let rtx = DeviceProfile::for_nvidia("NVIDIA GeForce RTX 5090", "cuda", 32, 65536, true);
    let mut dgpu_graph = base_host();
    let (_gpu, vram_dom) = rtx.enrich_resource_graph(&mut dgpu_graph, 32 * GIB);
    dgpu_graph.validate(false).unwrap();
    assert!(!dgpu_graph.is_single_backing_uma());
    assert_eq!(dgpu_graph.backing_groups.len(), 2);
    assert_eq!(dgpu_graph.backing_groups[1].kind, BackingKind::Gddr);
    assert!(
        dgpu_graph
            .links
            .iter()
            .any(|l| l.mechanism == TransferMechanism::Dma && l.dst == vram_dom)
    );
}

#[test]
fn nvidia_gcp_profiles_match_specs() {
    use crate::topo::{
        AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, ComputeKind,
        ComputeNode, ComputeNodeId, InlineContentionGroups, ProvenanceTag, ResourceGraph,
    };

    let l4 = DeviceProfile::detect("NVIDIA L4", "cuda", 32, 65536, true, false);
    assert_eq!(l4.family, TargetFamily::NvidiaGpu);
    assert_eq!(l4.estimated_bandwidth_gbs, 300.0);
    assert_eq!(l4.estimated_tflops_fp16, 121.0);
    assert_eq!(l4.last_level_cache_bytes, 48 * 1024 * 1024);

    let l40s = DeviceProfile::detect("NVIDIA L40S", "cuda", 32, 65536, true, false);
    assert_eq!(l40s.estimated_bandwidth_gbs, 864.0);
    assert_eq!(l40s.estimated_tflops_fp16, 362.0);
    assert_eq!(l40s.last_level_cache_bytes, 96 * 1024 * 1024);

    let a100 = DeviceProfile::detect("NVIDIA A100-SXM4-80GB", "cuda", 32, 65536, true, false);
    assert_eq!(a100.estimated_bandwidth_gbs, 2039.0);
    assert_eq!(a100.estimated_tflops_fp16, 312.0);
    assert_eq!(a100.last_level_cache_bytes, 40 * 1024 * 1024);

    let t4 = DeviceProfile::detect("Tesla T4", "cuda", 32, 49152, true, false);
    assert_eq!(t4.estimated_bandwidth_gbs, 300.0);
    assert_eq!(t4.estimated_tflops_fp16, 65.0);
    assert_eq!(t4.last_level_cache_bytes, 4 * 1024 * 1024);

    let mut hbm_graph = ResourceGraph {
        backing_groups: vec![BackingGroup {
            id: BackingGroupId(0),
            name: "host_system_ram".to_owned(),
            kind: BackingKind::DdrNuma,
            physical_bytes: 64 * GIB,
            os_reserved_bytes: 4 * GIB,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: None,
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::OsDiscovery {
                source: "test".to_owned(),
            },
        }],
        alloc_domains: vec![AllocDomain {
            id: AllocDomainId(0),
            name: "host_ram".to_owned(),
            backing: BackingGroupId(0),
            alignment_bytes: 4096,
            domain_cap_bytes: None,
            pinned_dma_capable: true,
            direct_io_capable: true,
            supports_inline_bypass: false,
            virtual_addr_space: 0,
        }],
        compute_nodes: vec![ComputeNode {
            id: ComputeNodeId(0),
            name: "host_cpu".to_owned(),
            kind: ComputeKind::Cpu,
            effective_tflops_fp16: 1.0,
            effective_tops_int8: 2.0,
            dispatch_overhead_us: 10.0,
            max_power_watts: None,
            contention_groups: InlineContentionGroups::new(),
            provenance: ProvenanceTag::OsDiscovery {
                source: "test".to_owned(),
            },
        }],
        mapping_aliases: Vec::new(),
        links: Vec::new(),
        contention_groups: Vec::new(),
    };
    let _ = a100.enrich_resource_graph(&mut hbm_graph, 80 * GIB);
    assert_eq!(hbm_graph.backing_groups[1].kind, BackingKind::Hbm);
}
