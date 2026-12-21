use super::*;
use crate::memory::MemoryTopology;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn smbios_single_bank_underreport_preserves_builtin_uma_bandwidth() {
    let mut prof = DeviceProfile::for_adreno("Qualcomm Adreno X2-90 GPU", "wgpu", 64, 32768, false);
    let built_in = prof.estimated_bandwidth_gbs;
    let single_bank = MemoryTopology::from_dimms(
        vec![crate::memory::DimmInfo {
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
        SyncGraphPolicy::PeriodicLayerSync { every_n_layers: 4 }
    );
    assert_eq!(adreno_plan.max_safe_prefill_batch, 64);
    assert_eq!(adreno_plan.chunk_tensors_above_bytes, GIB);
    assert!(adreno_plan.device_local_heap_cap_bytes.is_some());
    assert!(adreno_plan.prefer_ssd_offload_tables);
}
