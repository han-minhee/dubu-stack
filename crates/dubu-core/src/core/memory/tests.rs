use crate::core::CoreError;

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn uma_budget_24gb_reserves_os_headroom_and_counts_host_weights() {
    let mut budget = MemoryBudget::for_system(24 * GIB);
    // 15% of 24 GiB = 3.6 GiB (>= 3.5 GiB floor) -> ~20.4 GiB allocatable
    assert!(budget.reserve_bytes >= (7 * GIB) / 2);
    let allocatable = budget.allocatable_bytes();
    assert!(allocatable > 20 * GIB && allocatable < 21 * GIB);

    // GPU weights (10 GiB) + host weights (8 GiB) + KV (1 GiB) + scratch (1 GiB) = 20 GiB -> fits
    budget
        .admit_with_host(10 * GIB, 8 * GIB, GIB, GIB)
        .expect("20 GiB total fits within ~20.4 GiB allocatable");
    assert_eq!(budget.allocated_bytes(), 20 * GIB);

    // Exceeding allocatable via combined GPU + host weights is rejected
    let err = budget
        .admit_with_host(12 * GIB, 8 * GIB, GIB, 0)
        .expect_err("21 GiB total must exceed ~20.4 GiB allocatable");
    assert!(matches!(err, CoreError::OutOfUmaMemory(_)));
}

#[test]
fn uma_budget_tier_reserve_scales_for_large_uma() {
    let budget_64 = MemoryBudget::for_system(64 * GIB);
    let budget_128 = MemoryBudget::for_system(128 * GIB);
    let budget_192 = MemoryBudget::for_system(192 * GIB);
    let budget_512 = MemoryBudget::for_system(512 * GIB);
    if cfg!(target_os = "macos") {
        assert_eq!(budget_64.reserve_bytes, 8 * GIB);
        assert_eq!(budget_128.reserve_bytes, 12 * GIB);
        assert_eq!(budget_192.reserve_bytes, 16 * GIB);
        assert_eq!(budget_512.reserve_bytes, 16 * GIB);
    } else {
        assert!(budget_64.reserve_bytes <= 8 * GIB);
        assert_eq!(budget_128.reserve_bytes, 10 * GIB);
        assert_eq!(budget_192.reserve_bytes, 12 * GIB);
        assert_eq!(budget_512.reserve_bytes, 12 * GIB);
    }
}

#[test]
fn uma_budget_excludes_ssd_offload_from_ram_admission() {
    let mut budget = MemoryBudget::for_system(24 * GIB);
    // 36 GiB SSD-offloaded Engram table + 256 MiB DRAM hot cache fits easily in 24 GiB UMA.
    budget
        .admit_with_offload(
            14 * GIB,
            256 * 1024 * 1024,
            36 * GIB,
            2 * GIB,
            512 * 1024 * 1024,
        )
        .expect("36 GiB SSD offload must not count against UMA RAM");
    assert_eq!(budget.ssd_offload_bytes, 36 * GIB);
    assert!(budget.allocated_bytes() < 17 * GIB);
}

#[test]
fn uma_budget_admit_with_npu_tracks_and_rejects_oom() {
    let mut budget = MemoryBudget::for_system(24 * GIB);
    budget
        .admit_with_npu(
            14 * GIB,
            0,
            0,
            2 * GIB,
            512 * 1024 * 1024,
            2 * GIB,
            512 * 1024 * 1024,
        )
        .expect("19 GiB combined GPU + NPU must fit in 24 GiB UMA");
    assert_eq!(budget.npu_weights_bytes, 2 * GIB);
    assert_eq!(budget.npu_scratch_bytes, 512 * 1024 * 1024);
    assert_eq!(budget.allocated_bytes(), 19 * GIB);

    let err = budget
        .admit_with_npu(
            14 * GIB,
            0,
            0,
            6 * GIB,
            512 * 1024 * 1024,
            2 * GIB,
            512 * 1024 * 1024,
        )
        .expect_err("23 GiB combined GPU + NPU must fail UMA admission");
    assert!(matches!(err, CoreError::OutOfUmaMemory(_)));
}

#[test]
fn smbios_type17_parses_asymmetrical_48g_plus_8g_flex_mode() {
    let mut raw = Vec::new();
    // Record 1: 48 GiB (size=0x7FFF, ext_size=49152 MiB), speed=5600, cfg_speed=5600
    let mut rec1 = vec![0u8; 100];
    rec1[0] = 17; // Type 17
    rec1[1] = 100; // length
    rec1[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
    rec1[0x0C..0x0E].copy_from_slice(&0x7FFFu16.to_le_bytes());
    rec1[0x10] = 1; // device locator string #1
    rec1[0x11] = 2; // bank locator string #2
    rec1[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
    rec1[0x1C..0x20].copy_from_slice(&49152u32.to_le_bytes());
    rec1[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
    raw.extend_from_slice(&rec1);
    raw.extend_from_slice(b"Controller0-ChannelA-DIMM0\0BANK 0\0\0");

    // Record 2: 8 GiB (size=0x2000 MiB), speed=5600, cfg_speed=5600
    let mut rec2 = vec![0u8; 100];
    rec2[0] = 17;
    rec2[1] = 100;
    rec2[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
    rec2[0x0C..0x0E].copy_from_slice(&0x2000u16.to_le_bytes());
    rec2[0x10] = 1;
    rec2[0x11] = 2;
    rec2[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
    rec2[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
    raw.extend_from_slice(&rec2);
    raw.extend_from_slice(b"Controller1-ChannelA-DIMM0\0BANK 1\0\0");

    let dimms = parse_smbios_type17(&raw);
    assert_eq!(dimms.len(), 2);
    assert_eq!(dimms[0].capacity_bytes, 48 * GIB);
    assert_eq!(dimms[1].capacity_bytes, 8 * GIB);
    assert_ne!(dimms[0].channel_key, dimms[1].channel_key);

    let total_os = (55.51 * (GIB as f64)) as u64;
    let topo = MemoryTopology::from_dimms(dimms, total_os, "test-smbios");
    assert_eq!(topo.populated_channels, 2);
    assert!(topo.is_asymmetrical);
    assert_eq!(topo.fast_interleaved_bytes, 16 * GIB);
    assert_eq!(topo.slow_tail_bytes, total_os - 16 * GIB);
    assert!((topo.per_channel_bandwidth_gbs - 44.8).abs() < 1e-6);
    assert!((topo.peak_interleaved_bandwidth_gbs - 89.6).abs() < 1e-6);
    assert!((topo.peak_tail_bandwidth_gbs - 44.8).abs() < 1e-6);

    let bw_inside = topo.effective_bandwidth_gbs(12 * GIB, 2 * GIB);
    let bw_spill = topo.effective_bandwidth_gbs(36 * GIB, 2 * GIB);
    assert!((bw_inside - 89.6).abs() < 1e-6);
    assert!(bw_spill < bw_inside && bw_spill > 44.8);

    let budget = MemoryBudget::for_topology(&topo);
    assert!(budget.is_asymmetrical);
    assert_eq!(budget.fast_interleaved_bytes, 16 * GIB);
}

#[test]
fn memory_topology_symmetric_dual_and_quad_and_env_override() {
    let sym2 = MemoryTopology::from_channels(&[(32 * GIB, 8000), (32 * GIB, 8000)], 64 * GIB);
    assert!(!sym2.is_asymmetrical);
    assert_eq!(sym2.fast_interleaved_bytes, 64 * GIB);
    assert_eq!(sym2.slow_tail_bytes, 0);
    assert!((sym2.peak_interleaved_bandwidth_gbs - 128.0).abs() < 1e-6);

    let sym4 = MemoryTopology::from_channels(
        &[
            (32 * GIB, 8000),
            (32 * GIB, 8000),
            (32 * GIB, 8000),
            (32 * GIB, 8000),
        ],
        128 * GIB,
    );
    assert!(!sym4.is_asymmetrical);
    assert_eq!(sym4.populated_channels, 4);
    assert!((sym4.peak_interleaved_bandwidth_gbs - 256.0).abs() < 1e-6);

    let parsed = parse_memory_channels_override("8G+48G@5600", 56 * GIB).unwrap();
    assert!(parsed.is_asymmetrical);
    assert_eq!(parsed.fast_interleaved_bytes, 16 * GIB);
    assert!((parsed.peak_interleaved_bandwidth_gbs - 89.6).abs() < 1e-6);
}

#[test]
fn windows_wddm_memory_info_heap_cap_and_recommendations() {
    let info = WddmMemoryInfo {
        total_phys_bytes: 48 * GIB,
        avail_phys_bytes: 24 * GIB,
        dxgi_adapter_name: Some("Qualcomm(R) Adreno(TM) X2-90 GPU".into()),
        dxgi_dedicated_video_bytes: 128 * 1024 * 1024,
        dxgi_dedicated_system_bytes: 0,
        dxgi_shared_system_bytes: 32 * GIB,
        dxgi_local_budget_bytes: 31 * GIB,
        dxgi_local_usage_bytes: 0,
        vulkan_device_local_heap_bytes: Some(24 * GIB),
        registry_commit_limit_pct: None,
        registry_commit_limit_max_pct: None,
    };
    // Vulkan backend is bound by min(vulkan 24 GiB, dxgi 31 GiB) * 0.90 = 21.6 GiB.
    let vk_cap = info.effective_gpu_heap_cap_bytes("wgpu");
    assert_eq!(vk_cap, ((24 * GIB) as f64 * 0.90) as u64);
    // DX12 backend uses DXGI local budget (31 GiB * 0.90 = 27.9 GiB).
    let dx_cap = info.effective_gpu_heap_cap_bytes("wgpu-dx12");
    assert_eq!(dx_cap, ((31 * GIB) as f64 * 0.90) as u64);
    assert!(dx_cap > vk_cap);
    assert_eq!(info.recommended_commit_limit_pct(), 90);
    assert!(info.overflow_host_ram_budget_bytes("wgpu") >= 21 * GIB);

    // If Vulkan heap is raised (e.g., via dxgmms2 override / AMD VGM), effective cap rises too.
    let raised = WddmMemoryInfo {
        dxgi_local_budget_bytes: 42 * GIB,
        vulkan_device_local_heap_bytes: Some(42 * GIB),
        ..info
    };
    assert_eq!(
        raised.effective_gpu_heap_cap_bytes("wgpu"),
        ((42 * GIB) as f64 * 0.90) as u64
    );

    #[cfg(target_os = "windows")]
    {
        let live = WddmMemoryInfo::detect().expect("live Windows WDDM probe");
        assert!(live.total_phys_bytes > 0);
        assert!(live.effective_gpu_heap_cap_bytes("wgpu") > 0);
    }
}

#[test]
fn apply_memory_config_to_graph_clamps_gpu_and_adds_storage_tiers() {
    use super::*;
    use crate::core::ssd::SsdOffloadConfig;
    use crate::topo::{BackingKind, ProvenanceTag, strix_halo_128gb};

    let mut graph = strix_halo_128gb(ProvenanceTag::VendorSpec);
    let mem = MemoryTiersConfig {
        auto_detect: true,
        policy: MemoryTierPolicy::Auto,
        channels: None,
        gpu_heap_cap_gb: Some(64.0),
        topology_file: None,
        tiers: vec![
            SpillTierConfig {
                id: "nvme-fast".to_owned(),
                kind: SpillTierKind::NvmeSsd,
                access: Some(SpillAccessPath::DirectBlockIo),
                capacity_gib: Some(32.0),
                bandwidth_gbs: Some(7.0),
                latency_us: Some(25.0),
                path: Some(std::env::temp_dir().join("dubu_test_nvme")),
                cache_mb: None,
                io_threads: Some(4),
                direct_io: Some(true),
                daily_tbw_budget_gb: Some(300.0),
                enabled: Some(true),
            },
            SpillTierConfig {
                id: "cold-hdd".to_owned(),
                kind: SpillTierKind::Hdd,
                access: None,
                capacity_gib: Some(256.0),
                bandwidth_gbs: None,
                latency_us: None,
                path: Some(std::env::temp_dir().join("dubu_test_hdd")),
                cache_mb: None,
                io_threads: None,
                direct_io: None,
                daily_tbw_budget_gb: None,
                enabled: Some(true),
            },
        ],
    };

    apply_memory_config_to_graph(&mut graph, &mem, &SsdOffloadConfig::default()).unwrap();
    graph.validate(false).unwrap();
    let nvme = graph
        .backing_groups
        .iter()
        .find(|b| b.name == "nvme-fast")
        .expect("nvme-fast backing group");
    assert_eq!(nvme.kind, BackingKind::Nvme);
    assert_eq!(nvme.endurance_budget_bytes_per_day, Some(300_000_000_000));
    let hdd = graph
        .backing_groups
        .iter()
        .find(|b| b.name == "cold-hdd")
        .expect("cold-hdd backing group");
    assert_eq!(hdd.kind, BackingKind::Hdd);
    assert!(
        graph
            .links
            .iter()
            .any(|l| l.name == "nvme-fast-to-host" && l.verified)
    );
    assert!(
        graph
            .links
            .iter()
            .any(|l| l.name == "cold-hdd-to-host" && !l.verified)
    );
    assert!(
        graph
            .alloc_domains
            .iter()
            .any(|d| d.domain_cap_bytes == Some(64 * GIB))
    );
}

#[test]
fn tiered_block_cascade_demotes_promotes_and_enforces_tbw_budget() {
    use super::*;
    use std::sync::Arc;

    let tmp_dir = std::env::temp_dir().join(format!(
        "dubu_cascade_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let ram_tier = SpillTierConfig {
        id: "slow-ram".to_owned(),
        kind: SpillTierKind::SlowRam,
        access: Some(SpillAccessPath::HostStaged),
        capacity_gib: None,
        bandwidth_gbs: None,
        latency_us: None,
        path: None,
        cache_mb: None,
        io_threads: None,
        direct_io: None,
        daily_tbw_budget_gb: None,
        enabled: Some(true),
    };
    let disk_tier = SpillTierConfig {
        id: "ssd-spill".to_owned(),
        kind: SpillTierKind::NvmeSsd,
        access: Some(SpillAccessPath::BufferedFileIo),
        capacity_gib: Some(1.0 / 1024.0), // 1 MiB
        bandwidth_gbs: None,
        latency_us: None,
        path: Some(tmp_dir.clone()),
        cache_mb: None,
        io_threads: Some(2),
        direct_io: Some(false),
        // Allow exactly 12 KiB written (3 blocks of 4 KiB).
        daily_tbw_budget_gb: Some(12288.0 / 1_000_000_000.0),
        enabled: Some(true),
    };

    let ch_ram = Box::new(RamLruChannel::new(&ram_tier, 4096));
    let ch_ssd = Box::new(DirectBlockChannel::create_in_dir(&disk_tier, 4096, "test").unwrap());
    let cascade = TieredBlockCascade::new(vec![ch_ram, ch_ssd], PromotionPolicy::PromoteOneLevel);

    for k in 1..=3u64 {
        cascade.put(k, Arc::new(vec![k as u8; 4096])).unwrap();
    }
    assert!(cascade.contains(1));
    assert!(cascade.contains(2));
    assert!(cascade.contains(3));

    // Reading evicted block 1 promotes it back to tier 0 and demotes block 3 into SSD.
    let (tier_idx, data) = cascade.get(1).unwrap().expect("block 1 present");
    assert_eq!(tier_idx, 1);
    assert_eq!(data[0], 1);
    assert!(cascade.contains(3));

    // 4th SSD write exceeds 12 KiB daily TBW budget -> suppressed, not errored.
    cascade.put(4, Arc::new(vec![4u8; 4096])).unwrap();
    cascade.put(5, Arc::new(vec![5u8; 4096])).unwrap();
    let stats = cascade.stats();
    assert!(stats[1].tbw_suppressed_puts >= 1);

    drop(cascade);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn tier_channel_registry_supports_custom_override_for_hdd() {
    use super::*;
    use std::sync::Arc;

    let mut reg = TierChannelRegistry::new();
    let hdd = SpillTierConfig {
        id: "cold-hdd".to_owned(),
        kind: SpillTierKind::Hdd,
        access: None, // default Unimplemented
        capacity_gib: Some(1.0),
        bandwidth_gbs: None,
        latency_us: None,
        path: None,
        cache_mb: None,
        io_threads: None,
        direct_io: None,
        daily_tbw_budget_gb: None,
        enabled: Some(true),
    };
    reg.register_kind(
        SpillTierKind::Hdd,
        Arc::new(|t, _rec, _pfx| Ok(Box::new(RamLruChannel::new(t, 8192)))),
    );
    let cascade = reg
        .open_cascade(&[&hdd], 4096, "hdd", PromotionPolicy::None)
        .unwrap();
    assert_eq!(cascade.len(), 1);
    cascade.put(7, Arc::new(vec![0xAB; 4096])).unwrap();
    assert_eq!(cascade.get(7).unwrap().unwrap().1[0], 0xAB);
}
