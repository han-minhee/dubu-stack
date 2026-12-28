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

#[test]
fn detects_unowned_and_future_targets_accurately() {
    // NVIDIA DGX Spark / RTX Spark / GB10 (unified UMA, 24 MiB L2)
    for name in ["NVIDIA RTX Spark", "NVIDIA DGX Spark", "NVIDIA GB10"] {
        let p = DeviceProfile::detect(name, "cuda", 32, 65536, true, true);
        assert_eq!(p.family, TargetFamily::NvidiaGpu, "family for {name}");
        assert!(p.unified_memory, "unified for {name}");
        assert_eq!(p.estimated_bandwidth_gbs, 273.0, "bw for {name}");
        assert_eq!(p.estimated_tflops_fp16, 250.0, "tflops for {name}");
        assert_eq!(p.last_level_cache_bytes, 24 * 1024 * 1024, "l2 for {name}");
    }

    // NVIDIA RTX 5090 / 5080 / 5070 / PRO 6000 Blackwell & GB200 / B300 / GH200
    let rtx5090 = DeviceProfile::detect("NVIDIA GeForce RTX 5090", "cuda", 32, 65536, true, false);
    assert_eq!(rtx5090.family, TargetFamily::NvidiaGpu);
    assert!(!rtx5090.unified_memory);
    assert_eq!(rtx5090.estimated_bandwidth_gbs, 1792.0);
    assert_eq!(rtx5090.last_level_cache_bytes, 96 * 1024 * 1024);

    let rtx5080 = DeviceProfile::detect("NVIDIA GeForce RTX 5080", "cuda", 32, 65536, true, false);
    assert_eq!(rtx5080.estimated_bandwidth_gbs, 960.0);

    let pro6000 = DeviceProfile::detect("NVIDIA RTX PRO 6000", "cuda", 32, 65536, true, false);
    assert_eq!(pro6000.estimated_bandwidth_gbs, 1792.0);
    assert_eq!(pro6000.last_level_cache_bytes, 128 * 1024 * 1024);

    let b300 = DeviceProfile::detect("NVIDIA B300", "cuda", 32, 65536, true, false);
    assert_eq!(b300.family, TargetFamily::NvidiaGpu);
    assert_eq!(b300.estimated_bandwidth_gbs, 8000.0);
    assert_eq!(b300.last_level_cache_bytes, 126 * 1024 * 1024);

    let gh200 = DeviceProfile::detect("NVIDIA GH200", "cuda", 32, 65536, true, true);
    assert!(gh200.unified_memory);
    assert_eq!(gh200.estimated_bandwidth_gbs, 4000.0);
    assert_eq!(gh200.last_level_cache_bytes, 50 * 1024 * 1024);

    // AMD RDNA 4 (RX 9070 / R9700 / gfx1200 / gfx1201)
    for name in [
        "RX 9070 XT",
        "AMD Radeon RX 9070 (gfx1201)",
        "AMD Radeon gfx1200",
        "AMD Radeon AI PRO R9700",
    ] {
        let p = DeviceProfile::detect(name, "rocm-hip", 32, 65536, true, false);
        assert_eq!(p.family, TargetFamily::AmdDiscrete, "family for {name}");
        assert!(!p.unified_memory, "discrete for {name}");
        assert_eq!(p.estimated_bandwidth_gbs, 640.0, "bw for {name}");
        assert_eq!(p.plane_dim, 32, "wave32 for {name}");
    }

    // AMD CDNA 4 (MI350 / MI355 / gfx950)
    let mi350 = DeviceProfile::detect(
        "AMD Instinct MI350X (gfx950)",
        "rocm-hip",
        64,
        65536,
        true,
        false,
    );
    assert_eq!(mi350.family, TargetFamily::AmdDiscrete);
    assert_eq!(mi350.plane_dim, 64);
    assert_eq!(mi350.estimated_bandwidth_gbs, 8000.0);
    assert_eq!(mi350.max_shared_mem_bytes, 163840);

    // Intel Arc B580 / B570 / Battlemage discrete vs Panther Lake iGPU
    for (name, bw) in [
        ("Arc B580", 456.0),
        ("Intel Arc B570", 380.0),
        ("Intel Battlemage", 456.0),
        ("Intel Arc A770", 560.0),
    ] {
        let p = DeviceProfile::detect(name, "wgpu-vulkan", 16, 65536, true, false);
        assert_eq!(p.family, TargetFamily::IntelGpu, "family for {name}");
        assert!(!p.unified_memory, "discrete for {name}");
        assert_eq!(p.estimated_bandwidth_gbs, bw, "bw for {name}");
    }
    let ptl = DeviceProfile::detect(
        "Intel Panther Lake Graphics",
        "wgpu-vulkan",
        16,
        49152,
        true,
        true,
    );
    assert_eq!(ptl.family, TargetFamily::IntelGpu);
    assert!(ptl.unified_memory);
    assert_eq!(ptl.estimated_bandwidth_gbs, 153.6);

    // Apple M5 Ultra
    for (name, backend) in [
        ("Apple M5 Ultra", "metal-native"),
        ("M5 Ultra", "metal-native"),
    ] {
        let p = DeviceProfile::detect(name, backend, 32, 32768, true, true);
        assert_eq!(p.family, TargetFamily::AppleSilicon, "family for {name}");
        assert!(p.is_apple_m5_plus());
        assert_eq!(p.estimated_bandwidth_gbs, 1200.0);
        assert_eq!(p.last_level_cache_bytes, 64 * 1024 * 1024);
    }

    // Qualcomm Snapdragon X3
    for name in [
        "Snapdragon X3 GPU",
        "Qualcomm Adreno X3-95",
        "Snapdragon X3",
    ] {
        let p = DeviceProfile::detect(name, "wgpu", 64, 32768, false, true);
        assert_eq!(p.family, TargetFamily::QualcommAdreno, "family for {name}");
        assert_eq!(p.estimated_bandwidth_gbs, 256.0, "bw for {name}");
    }
}

#[test]
fn calibration_v1_and_v2_roundtrip_and_profile_application() {
    // 1. Legacy v1 JSON loads cleanly with v2 fields defaulted to None.
    let v1_json = r#"{
        "schema_version": 1,
        "fingerprint": "hip_gfx1151_v1",
        "adapter_name": "AMD Radeon 8060S (gfx1151)",
        "measured_stream_read_gbs": 238.5,
        "measured_stream_copy_gbs": 215.2,
        "dense_gemv_max_batch": 10,
        "q4k_ksplit": 1,
        "kv_row_pad_bytes": 64
    }"#;
    let v1 = HardwareCalibration::from_json_str(v1_json).expect("v1 calibration should load");
    assert_eq!(v1.schema_version, 1);
    assert_eq!(v1.measured_stream_read_gbs, 238.5);
    assert_eq!(v1.measured_tflops_fp16, None);
    assert_eq!(v1.measured_tflops_int8, None);
    assert_eq!(v1.tile_hints, None);
    assert_eq!(v1.rdma_link, None);

    // Reject unsupported schema versions.
    assert!(
        HardwareCalibration::from_json_str(
            r#"{"schema_version": 99, "fingerprint":"x","adapter_name":"y","measured_stream_read_gbs":1.0,"measured_stream_copy_gbs":1.0}"#
        )
        .is_none()
    );

    // 2. v2 JSON roundtrip + RDMA merge preserves existing STREAM/TFLOPS/tile hints.
    let dir = std::env::temp_dir().join("dubu_hw_cal_v2_test");
    let path = dir.join("future_gpu_v2.json");
    let mut cal = HardwareCalibration::new_v2("hip_gfx1300", "AMD gfx1300", 1120.0, 990.0);
    cal.measured_tflops_fp16 = Some(195.0);
    cal.measured_tflops_int8 = Some(390.0);
    cal.tile_hints = Some(TileHints {
        gemv_rpp: Some(2),
        gemv_wpg: Some(4),
        gemm_tile_bk: Some(64),
        prefill_max_batch: Some(1024),
    });
    cal.save_to_path(&path).unwrap();

    HardwareCalibration::save_rdma_link_to_path(
        &path,
        "hip_gfx1300",
        "AMD gfx1300",
        RdmaLinkCalibration {
            transport: Some("usb4-rdma".into()),
            measured_bw_gbs: Some(4.2),
            measured_rtt_us: Some(14.5),
            measured_allreduce_bw_gbs: Some(3.8),
        },
    )
    .unwrap();

    let loaded = HardwareCalibration::load_from_path(&path).expect("v2 calibration should load");
    assert_eq!(
        loaded.schema_version,
        HardwareCalibration::CURRENT_SCHEMA_VERSION
    );
    assert_eq!(loaded.measured_stream_read_gbs, 1120.0);
    assert_eq!(loaded.measured_tflops_fp16, Some(195.0));
    assert_eq!(loaded.measured_tflops_int8, Some(390.0));
    assert_eq!(loaded.tile_hints.as_ref().unwrap().gemm_tile_bk, Some(64));
    assert_eq!(
        loaded.rdma_link.as_ref().unwrap().measured_rtt_us,
        Some(14.5)
    );

    // 3. Apply v2 calibration to an unseen synthetic GPU and confirm analytical ComputePlan updates.
    let mut prof = DeviceProfile::detect("AMD gfx1300", "rocm-hip", 32, 65536, true, false);
    prof.apply_calibration(&loaded);
    assert!((prof.effective_bandwidth_gbs() - 1120.0).abs() < 1e-6);
    assert!((prof.effective_tflops_fp16() - 195.0).abs() < 1e-6);
    assert_eq!(prof.calibrated_gemv_rpp, Some(2));
    assert_eq!(prof.calibrated_tile_bk, Some(64));
    let plan = prof.compute_plan_for_os(
        "linux",
        128 * GIB,
        true,
        true,
        false,
        false,
        false,
        64 * GIB,
        None,
    );
    assert_eq!(plan.tile_bk, 64);
    assert_eq!(plan.gemv_rpp, 2);
    assert!((plan.capabilities.calibrated_bandwidth_gbs - 1120.0).abs() < 1e-6);
    assert!((plan.capabilities.calibrated_tflops_fp16 - 195.0).abs() < 1e-6);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn future_synthetic_gpus_auto_tune_from_capabilities_without_sku_tables() {
    use std::collections::BTreeMap;
    let empty = BTreeMap::new();

    // 1. AMD RDNA 5 / UDNA (`gfx1300`) — no SKU name required
    let gfx1300 = DeviceProfile::detect("gfx1300", "rocm-hip", 32, 65536, true, false);
    assert_eq!(gfx1300.family, TargetFamily::AmdDiscrete);
    assert_eq!(gfx1300.arch_gen, Some(ArchGen::AmdGfx(1300)));
    assert!(!gfx1300.unified_memory);
    let gfx1300_plan = gfx1300.compute_plan_for_os(
        "linux",
        128 * GIB,
        true,
        true,
        false,
        false,
        false,
        48 * GIB,
        None,
    );
    assert_eq!(gfx1300_plan.capabilities.mma_kind, MmaKind::Wmma16x16);
    assert_eq!(gfx1300_plan.tile_bk, 64);
    assert_eq!(gfx1300_plan.gemv_rpp, 2);
    assert_eq!(gfx1300_plan.rq_wmma, RqWmmaPolicy::Hybrid);
    assert!(gfx1300_plan.gpu_graph);
    assert_eq!(gfx1300_plan.max_safe_prefill_batch, 1536);
    let gfx1300_recipe =
        ExecutionRecipe::resolve("auto", &gfx1300, "Gemma4", false, &empty).unwrap();
    assert_eq!(gfx1300_recipe.name, "amd-rdna4-discrete");

    // 2. NVIDIA Rubin (`sm_130`) — forward-compatible numeric SM parsing
    let sm130 = DeviceProfile::detect("NVIDIA Rubin sm_130", "cuda", 32, 98304, true, false);
    assert_eq!(sm130.family, TargetFamily::NvidiaGpu);
    assert_eq!(sm130.arch_gen, Some(ArchGen::NvidiaSm(130)));
    assert!(sm130.arch_gen.unwrap().is_nvidia_sm_at_least(130));
    let sm130_plan = sm130.compute_plan_for_os(
        "linux",
        192 * GIB,
        true,
        true,
        false,
        false,
        false,
        96 * GIB,
        None,
    );
    assert_eq!(sm130_plan.capabilities.mma_kind, MmaKind::Wmma16x16);
    assert_eq!(sm130_plan.tile_bk, 64);
    assert_eq!(sm130_plan.gemv_rpp, 2);
    assert_eq!(sm130_plan.max_safe_prefill_batch, 2048);
    assert!(sm130_plan.gpu_graph);
    let sm130_recipe = ExecutionRecipe::resolve("auto", &sm130, "Gemma4", false, &empty).unwrap();
    assert_eq!(sm130_recipe.name, "nvidia-datacenter");
    assert!(!sm130_recipe.q8_0_i8_wmma);

    // 3. Apple M6 Max — numeric Apple M-gen scaling beyond M5
    let m6_max = DeviceProfile::detect("Apple M6 Max", "metal-native", 32, 32768, true, true);
    assert_eq!(m6_max.family, TargetFamily::AppleSilicon);
    assert_eq!(m6_max.arch_gen, Some(ArchGen::AppleM(6)));
    assert!(m6_max.is_apple_m5_plus());
    let m6_plan = m6_max.compute_plan_for_os(
        "macos",
        128 * GIB,
        false,
        false,
        true,
        false,
        true,
        96 * GIB,
        None,
    );
    assert_eq!(m6_plan.capabilities.mma_kind, MmaKind::Metal4CoopTensor);
    assert_eq!(
        m6_plan.prefill_graph_path,
        PrefillGraphPath::Metal4CooperativeTensor
    );
    assert_eq!(m6_plan.tile_bk, 64);
    assert_eq!(m6_plan.gemv_rpp, 2);
    assert_eq!(m6_plan.max_safe_prefill_batch, 512);
    let m6_recipe =
        ExecutionRecipe::resolve_for_host("auto", &m6_max, 128 * GIB, "Gemma4", false, &empty)
            .unwrap();
    assert_eq!(m6_recipe.name, "apple-m5-metal4");

    // 4. Intel Xe4 (discrete vs integrated)
    let xe4_dgpu =
        DeviceProfile::detect("Intel Xe4 Discrete", "wgpu-vulkan", 16, 65536, true, false);
    assert_eq!(xe4_dgpu.family, TargetFamily::IntelGpu);
    assert_eq!(xe4_dgpu.arch_gen, Some(ArchGen::IntelXe(4)));
    assert!(!xe4_dgpu.unified_memory);
    let xe4_plan = xe4_dgpu.compute_plan_for_os(
        "linux",
        64 * GIB,
        true,
        false,
        false,
        true,
        false,
        24 * GIB,
        None,
    );
    assert_eq!(xe4_plan.capabilities.mma_kind, MmaKind::IntelXmx8x16);
    assert_eq!(xe4_plan.tile_bk, 64);
    assert_eq!(xe4_plan.gemv_rpp, 2);
    assert_eq!(
        ExecutionRecipe::resolve("auto", &xe4_dgpu, "Gemma4", false, &empty)
            .unwrap()
            .name,
        "intel-arc-discrete"
    );

    let xe4_igpu =
        DeviceProfile::detect("Intel Xe4 Integrated", "wgpu-vulkan", 16, 49152, true, true);
    assert!(xe4_igpu.unified_memory);
    let xe4_igpu_plan = xe4_igpu.compute_plan_for_os(
        "windows",
        64 * GIB,
        true,
        false,
        false,
        true,
        false,
        32 * GIB,
        None,
    );
    assert_eq!(xe4_igpu_plan.tile_bk, 32);
    assert_eq!(
        ExecutionRecipe::resolve("auto", &xe4_igpu, "Gemma4", false, &empty)
            .unwrap()
            .name,
        "intel-core-ultra"
    );

    // 5. Adreno X3 / X4
    let adreno_x3 = DeviceProfile::detect("Adreno X3", "wgpu", 64, 32768, false, true);
    assert_eq!(adreno_x3.family, TargetFamily::QualcommAdreno);
    assert_eq!(adreno_x3.arch_gen, Some(ArchGen::AdrenoX(3)));
    let adreno_plan = adreno_x3.compute_plan_for_os(
        "windows",
        64 * GIB,
        false,
        false,
        false,
        false,
        false,
        32 * GIB,
        None,
    );
    assert_eq!(adreno_plan.max_safe_prefill_batch, 64);
    assert_eq!(adreno_plan.gemv_rpp, 2);
    assert_eq!(
        ExecutionRecipe::resolve("auto", &adreno_x3, "Gemma4", false, &empty)
            .unwrap()
            .name,
        "snapdragon-adreno"
    );

    // 6. Unseen future 256 GiB UMA GPU (zero SKU match) auto-tunes analytically via capabilities
    let uma256 = DeviceProfile::detect("FutureCorp NeuralGPU 9000", "wgpu", 32, 65536, true, true);
    assert_eq!(uma256.family, TargetFamily::GenericGpu);
    assert!(uma256.unified_memory);
    let uma256_plan = uma256.compute_plan_for_os(
        "linux",
        256 * GIB,
        true,
        true,
        false,
        false,
        false,
        200 * GIB,
        None,
    );
    assert_eq!(uma256_plan.size_profile, "180gb");
    assert_eq!(uma256_plan.capabilities.mma_kind, MmaKind::Wmma16x16);
    assert_eq!(uma256_plan.tile_bk, 64);
    assert_eq!(uma256_plan.gemv_rpp, 2);
    assert_eq!(uma256_plan.max_safe_prefill_batch, 2048);
    assert_eq!(uma256_plan.kv_dtype_hint, "q8");
    let cap_recipe = ExecutionRecipe::from_capabilities(&uma256_plan.capabilities, &uma256);
    assert_eq!(cap_recipe.rq_wmma, RqWmmaPolicy::Hybrid);
    assert_eq!(cap_recipe.max_batch_override, Some(2048));

    // 7. High-core CPU auto-scales prefill microbatch cleanly
    let mut big_cpu = DeviceProfile::detect("cpu", "cpu", 1, 32768, false, false);
    big_cpu.estimated_compute_units = 96;
    let big_cpu_plan = big_cpu.compute_plan_for_os(
        "linux",
        256 * GIB,
        false,
        false,
        false,
        false,
        false,
        64 * GIB,
        None,
    );
    assert_eq!(big_cpu_plan.max_safe_prefill_batch, 64);
    assert_eq!(big_cpu_plan.gemv_rpp, 1);
    assert_eq!(big_cpu_plan.kv_dtype_hint, "q8");
}
