use crate::topo::ids::{AllocDomainId, BackingGroupId, LinkId};
use crate::topo::model::{ProvenanceTag, TopoError};
use crate::topo::presets::strix_halo_128gb;
use crate::topo::probe::linux::{
    filter_cxl_regions, filter_nvme_char_devices, parse_cgroup_limit, parse_cgroup_memory_stat,
    parse_meminfo_bytes, parse_nodelist, parse_proc_self_cgroup,
};
use crate::topo::probe::smbios::{FlexModeTopology, parse_smbios_type17};
use crate::topo::toml_schema::parse_topology_toml;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn strix_halo_deduplicates_aliased_uma_backing() {
    let g = strix_halo_128gb(ProvenanceTag::VendorSpec);
    g.validate(false).expect("physical preset validates");
    assert!(g.is_single_backing_uma());
    // 128 GiB LPDDR5X (host_ram + igpu_gtt 96 GiB cap + npu_dma 32 GiB cap) MUST NOT sum to 256 GiB.
    assert_eq!(g.deduplicated_usable_volatile_bytes(), 116 * GIB);
    assert!(g.shares_backing(AllocDomainId(0), AllocDomainId(1)));
    assert!(g.shares_backing(AllocDomainId(0), AllocDomainId(2)));
    assert!(!g.shares_backing(AllocDomainId(0), AllocDomainId(3)));
    let route = g
        .best_route(AllocDomainId(0), AllocDomainId(1), 4 * GIB)
        .expect("zero-copy route exists");
    assert!(route.is_zero_copy_alias);
}

#[test]
fn simulated_provenance_rejected_in_physical_validation() {
    let g = strix_halo_128gb(ProvenanceTag::Simulated {
        seed: 42,
        model_ver: 1,
    });
    assert!(g.has_simulated_provenance());
    assert!(matches!(
        g.validate(false),
        Err(TopoError::SimulatedRejected(_))
    ));
    g.validate(true).expect("allowed in simulation context");
}

#[test]
fn unverified_links_are_excluded_from_routing() {
    let mut g = strix_halo_128gb(ProvenanceTag::VendorSpec);
    // Mark NVMe -> host_ram link unverified and ensure routing excludes it.
    let nvme_link = g
        .links
        .iter_mut()
        .find(|l| l.id == LinkId(3))
        .expect("nvme link");
    nvme_link.verified = false;
    assert!(
        g.best_route(AllocDomainId(3), AllocDomainId(0), 65536)
            .is_none()
    );
}

#[test]
fn toml_d9_schema_quarantines_simulated_pool() {
    let doc = r#"
schema_version = "0.1-rfc"
mode = "physical_with_sim_overlay_disabled"

[backing_groups.uma_lpddr5x]
kind = "lpddr_uma"
physical_bytes = 137438953472
os_reserved_bytes = 12884901888
allocatable_subregions = false

[backing_groups.nvme_gen5_0]
kind = "nvme"
physical_bytes = 2000000000000
os_reserved_bytes = 200000000000
endurance_budget_gb_per_day = 300

[backing_groups.sim_cxl_pool]
kind = "cxl_type3"
physical_bytes = 549755813888
provenance = "simulated"

[alloc_domains.host_ram]
backing = "uma_lpddr5x"
alignment_bytes = 4096
pinned_dma_capable = true
direct_io_capable = true

[alloc_domains.igpu_gtt]
backing = "uma_lpddr5x"
alignment_bytes = 4096
domain_cap_bytes = 103079215104

[alloc_domains.nvme_kv_direct]
backing = "nvme_gen5_0"
alignment_bytes = 4096
direct_io_capable = true
supports_inline_bypass = true

[contention_groups.soc_mem_ctrl]
kind = "mem_controller"
agg_bw_gb_per_sec = 215.0
max_power_watts = 120.0

[contention_groups.nvme_ctrl_0]
kind = "nvme_ctrl"
agg_bw_gb_per_sec = 12.0

[links.cpu_to_igpu_uma]
src = "host_ram"
dst = "igpu_gtt"
mechanism = "zero_copy_view"
coherence = "hardware_coherent"
eff_bw_gb_per_sec = 215.0
fixed_latency_us = 0.2
contention_groups = ["soc_mem_ctrl"]

[links.nvme_to_host_direct]
src = "nvme_kv_direct"
dst = "host_ram"
mechanism = "io_uring_cmd"
eff_bw_gb_per_sec = 12.0
fixed_latency_us = 65.0
min_efficient_bytes = 65536
max_queue_depth = 64
contention_groups = ["nvme_ctrl_0", "soc_mem_ctrl"]

[policies]
fast_path_uma_elide_copies = true
prefill_kv_write_path = "io_uring_cmd"
decode_prefetch_mode = "conservative_off"
npu_prefill_min_tokens = 256
npu_decode_enabled = false
decode_itl_p99_target_ms = 50.0
"#;
    let (graph, policies) = parse_topology_toml(doc).expect("valid D.9 TOML");
    assert!(!graph.has_simulated_provenance());
    assert_eq!(graph.backing_groups.len(), 2);
    assert_eq!(graph.deduplicated_usable_volatile_bytes(), 116 * GIB);
    assert!(graph.backing_group(BackingGroupId(0)).is_some());
    assert_eq!(policies.decode_prefetch_mode, "conservative_off");
    assert!(!policies.npu_decode_enabled);
}

#[test]
fn smbios_type17_parses_flex_mode_8g_plus_48g() {
    let mut raw = Vec::new();
    let mut rec1 = vec![0u8; 0x22];
    rec1[0] = 17;
    rec1[1] = 0x22;
    rec1[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
    rec1[0x0C..0x0E].copy_from_slice(&0x7FFFu16.to_le_bytes());
    rec1[0x10] = 1;
    rec1[0x11] = 2;
    rec1[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
    rec1[0x1C..0x20].copy_from_slice(&(49152u32).to_le_bytes());
    rec1[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
    raw.extend_from_slice(&rec1);
    raw.extend_from_slice(b"Controller0-ChannelA-DIMM0\0BANK 0\0\0");

    let mut rec2 = vec![0u8; 0x22];
    rec2[0] = 17;
    rec2[1] = 0x22;
    rec2[0x0A..0x0C].copy_from_slice(&64u16.to_le_bytes());
    rec2[0x0C..0x0E].copy_from_slice(&8192u16.to_le_bytes());
    rec2[0x10] = 1;
    rec2[0x11] = 2;
    rec2[0x15..0x17].copy_from_slice(&5600u16.to_le_bytes());
    rec2[0x20..0x22].copy_from_slice(&5600u16.to_le_bytes());
    raw.extend_from_slice(&rec2);
    raw.extend_from_slice(b"Controller1-ChannelA-DIMM0\0BANK 1\0\0");

    let dimms = parse_smbios_type17(&raw);
    assert_eq!(dimms.len(), 2);
    let flex = FlexModeTopology::from_dimms(dimms, 56 * GIB);
    assert!(flex.is_asymmetrical);
    assert_eq!(flex.fast_interleaved_bytes, 16 * GIB);
    assert_eq!(flex.slow_tail_bytes, 40 * GIB);
}

#[test]
fn linux_sysfs_parsers_work_cross_platform() {
    assert_eq!(
        parse_proc_self_cgroup("0::/user.slice/dubu.scope\n"),
        Some("/user.slice/dubu.scope".to_owned())
    );
    assert_eq!(parse_cgroup_limit("max\n"), None);
    assert_eq!(parse_cgroup_limit("68719476736\n"), Some(68_719_476_736));
    assert_eq!(
        parse_cgroup_memory_stat("anon 100\nfile 2048\ninactive_file 1536\nactive_file 512\n"),
        (2048, 512, 1536)
    );
    assert_eq!(
        parse_meminfo_bytes("MemTotal:       131072 kB\n", "MemTotal:"),
        Some(131072 * 1024)
    );
    assert_eq!(parse_nodelist("0-2,5"), vec![0, 1, 2, 5]);
    assert_eq!(
        filter_nvme_char_devices(&[
            "null".into(),
            "ng1n1".into(),
            "ng0n1".into(),
            "nvme0n1".into()
        ]),
        vec!["ng0n1".to_owned(), "ng1n1".to_owned()]
    );
    assert_eq!(
        filter_cxl_regions(&["root0".into(), "region2".into(), "region0".into()]),
        vec!["region0".to_owned(), "region2".to_owned()]
    );
}
