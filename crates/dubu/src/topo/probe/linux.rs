use serde::{Deserialize, Serialize};

/// Raw values read from Linux cgroup v2 (`memory.current`, `memory.high`, `memory.max`, `memory.stat`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupV2Raw {
    pub cgroup_path: String,
    pub current_bytes: u64,
    pub high_bytes: Option<u64>,
    pub max_bytes: Option<u64>,
    pub file_bytes: u64,
    pub active_file_bytes: u64,
    pub inactive_file_bytes: u64,
}

/// Initiator-target bandwidth/latency record read from ACPI HMAT sysfs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmatAccessInfo {
    pub node_id: u32,
    pub read_bandwidth_mb_s: Option<u64>,
    pub write_bandwidth_mb_s: Option<u64>,
    pub read_latency_ps: Option<u64>,
    pub write_latency_ps: Option<u64>,
}

/// Parse the unified cgroup v2 path (`0::/path`) from `/proc/self/cgroup`.
pub fn parse_proc_self_cgroup(content: &str) -> Option<String> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Parse a cgroup v2 limit file (`"max"` -> `None`, integer -> `Some(bytes)`).
pub fn parse_cgroup_limit(content: &str) -> Option<u64> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parse `file`, `active_file`, and `inactive_file` from cgroup v2 `memory.stat`.
pub fn parse_cgroup_memory_stat(content: &str) -> (u64, u64, u64) {
    let mut file = 0u64;
    let mut active = 0u64;
    let mut inactive = 0u64;
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Ok(n) = v.parse::<u64>() {
            match k {
                "file" => file = n,
                "active_file" => active = n,
                "inactive_file" => inactive = n,
                _ => {}
            }
        }
    }
    (file, active, inactive)
}

/// Parse `/proc/meminfo` entry (e.g. `"MemTotal:"`) in bytes.
pub fn parse_meminfo_bytes(content: &str, key: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

/// Parse memory tier node list (e.g. `"0-1,3"`) from `/sys/devices/virtual/memory_tiering/memory_tier*/nodelist`.
pub fn parse_nodelist(content: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in content.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((start, end)) = p.split_once('-') {
            if let (Ok(s), Ok(e)) = (start.trim().parse::<u32>(), end.trim().parse::<u32>())
                && s <= e
                && (e - s) < 1024
            {
                for id in s..=e {
                    out.push(id);
                }
            }
        } else if let Ok(id) = p.parse::<u32>() {
            out.push(id);
        }
    }
    out
}

/// Parse NVMe generic character device names (`ng0n1`, `ng1n1`, ...) from `/dev` entries.
pub fn filter_nvme_char_devices(entries: &[String]) -> Vec<String> {
    let mut out: Vec<String> = entries
        .iter()
        .filter(|name| {
            name.strip_prefix("ng").is_some_and(|rest| {
                rest.contains('n') && rest.bytes().all(|b| b.is_ascii_digit() || b == b'n')
            })
        })
        .cloned()
        .collect();
    out.sort();
    out
}

/// Parse CXL region directory names (`region0`, `region1`, ...) from `/sys/bus/cxl/devices`.
pub fn filter_cxl_regions(entries: &[String]) -> Vec<String> {
    let mut out: Vec<String> = entries
        .iter()
        .filter(|name| {
            name.strip_prefix("region")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .cloned()
        .collect();
    out.sort();
    out
}

#[cfg(target_os = "linux")]
pub fn read_cgroup_v2() -> Option<CgroupV2Raw> {
    use std::fs;
    use std::path::Path;
    let proc_cg = fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = parse_proc_self_cgroup(&proc_cg)?;
    let trimmed = rel.trim_start_matches('/');
    let base = Path::new("/sys/fs/cgroup").join(trimmed);
    let current_bytes = fs::read_to_string(base.join("memory.current"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())?;
    let high_bytes = fs::read_to_string(base.join("memory.high"))
        .ok()
        .and_then(|s| parse_cgroup_limit(&s));
    let max_bytes = fs::read_to_string(base.join("memory.max"))
        .ok()
        .and_then(|s| parse_cgroup_limit(&s));
    let (file_bytes, active_file_bytes, inactive_file_bytes) =
        fs::read_to_string(base.join("memory.stat"))
            .map(|s| parse_cgroup_memory_stat(&s))
            .unwrap_or((0, 0, 0));
    Some(CgroupV2Raw {
        cgroup_path: rel,
        current_bytes,
        high_bytes,
        max_bytes,
        file_bytes,
        active_file_bytes,
        inactive_file_bytes,
    })
}

#[cfg(target_os = "linux")]
pub fn probe_hmat_nodes() -> Vec<HmatAccessInfo> {
    use std::fs;
    use std::path::Path;
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/devices/system/node") else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(node_id) = name
            .strip_prefix("node")
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let char_dir = entry
            .path()
            .join("access0")
            .join("targets")
            .join("characteristics");
        let read_u64 = |f: &str| {
            fs::read_to_string(char_dir.join(f))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        };
        if Path::new(&char_dir).is_dir() {
            out.push(HmatAccessInfo {
                node_id,
                read_bandwidth_mb_s: read_u64("read_bandwidth"),
                write_bandwidth_mb_s: read_u64("write_bandwidth"),
                read_latency_ps: read_u64("read_latency"),
                write_latency_ps: read_u64("write_latency"),
            });
        }
    }
    out.sort_by_key(|h| h.node_id);
    out
}

#[cfg(target_os = "linux")]
pub(super) fn detect_meminfo_pair() -> (Option<u64>, Option<u64>) {
    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    (
        parse_meminfo_bytes(&meminfo, "MemTotal:"),
        parse_meminfo_bytes(&meminfo, "MemAvailable:"),
    )
}

#[cfg(target_os = "linux")]
pub(super) fn discover_graph() -> crate::topo::model::ResourceGraph {
    use std::fs;
    use std::path::Path;

    use crate::topo::ids::{
        AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups,
        LinkId,
    };
    use crate::topo::model::{
        AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
        ContentionGroup, ContentionKind, LinkEdge, MappingAlias, ProvenanceTag, ResourceGraph,
        TransferMechanism,
    };
    use crate::topo::probe::smbios::{FlexModeTopology, parse_smbios_type17};

    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let total_ram = parse_meminfo_bytes(&meminfo, "MemTotal:").unwrap_or(16 << 30);
    let os_reserved = (total_ram / 10).min(12 << 30);
    let flex = fs::read("/sys/firmware/dmi/tables/DMI")
        .ok()
        .map(|dmi| FlexModeTopology::from_dimms(parse_smbios_type17(&dmi), total_ram));
    let cg = read_cgroup_v2();
    let host_cap = cg
        .as_ref()
        .and_then(|c| c.max_bytes)
        .map(|m| m.min(total_ram));
    let hmat = probe_hmat_nodes();

    let uma_bg = BackingGroupId(0);
    let host_dom = AllocDomainId(0);
    let mem_cg = ContentionGroupId(0);
    let cpu = ComputeNodeId(0);
    let bw = flex
        .as_ref()
        .filter(|f| f.peak_interleaved_bw_bytes_per_sec > 0.0)
        .map(|f| f.peak_interleaved_bw_bytes_per_sec)
        .or_else(|| {
            hmat.first()
                .and_then(|h| h.read_bandwidth_mb_s)
                .map(|mb| mb as f64 * 1_000_000.0)
        })
        .unwrap_or(100_000_000_000.0);

    let mut graph = ResourceGraph {
        backing_groups: vec![BackingGroup {
            id: uma_bg,
            name: "host_system_ram".to_owned(),
            kind: BackingKind::DdrNuma,
            physical_bytes: total_ram,
            os_reserved_bytes: os_reserved,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: false,
            fast_interleaved_bytes: flex.as_ref().map(|f| f.fast_interleaved_bytes),
            slow_tail_bytes: flex.as_ref().map_or(0, |f| f.slow_tail_bytes),
            provenance: ProvenanceTag::OsDiscovery {
                source: "procfs_meminfo".to_owned(),
            },
        }],
        alloc_domains: vec![AllocDomain {
            id: host_dom,
            name: "host_ram".to_owned(),
            backing: uma_bg,
            alignment_bytes: 4096,
            domain_cap_bytes: host_cap,
            pinned_dma_capable: true,
            direct_io_capable: true,
            supports_inline_bypass: false,
            virtual_addr_space: 0,
        }],
        compute_nodes: vec![ComputeNode {
            id: cpu,
            name: "host_cpu".to_owned(),
            kind: ComputeKind::Cpu,
            effective_tflops_fp16: 1.5,
            effective_tops_int8: 4.0,
            dispatch_overhead_us: 10.0,
            max_power_watts: None,
            contention_groups: InlineContentionGroups::from([mem_cg]),
            provenance: ProvenanceTag::OsDiscovery {
                source: "procfs".to_owned(),
            },
        }],
        mapping_aliases: vec![MappingAlias {
            compute: cpu,
            domain: host_dom,
            coherence: CoherenceMode::HardwareCoherent,
            effective_bw_bytes_per_sec: bw,
            fixed_latency_us: 0.2,
        }],
        links: Vec::new(),
        contention_groups: vec![ContentionGroup {
            id: mem_cg,
            name: "host_mem_ctrl".to_owned(),
            kind: ContentionKind::MemController,
            agg_bw_bytes_per_sec: bw,
            max_power_watts: None,
            active_load_ewma: 0.0,
        }],
    };

    // Generalized DRM/KFD GTT probe (no hardcoded gfx target checks).
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("renderD") {
                continue;
            }
            let dev_dir = entry.path().join("device");
            let gtt_total = fs::read_to_string(dev_dir.join("mem_info_gtt_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(gtt_bytes) = gtt_total.filter(|&v| v > 0) {
                let gtt_dom = AllocDomainId(graph.alloc_domains.len() as u32);
                let igpu_id = ComputeNodeId(graph.compute_nodes.len() as u32);
                graph.backing_groups[0].kind = BackingKind::LpddrUma;
                graph.alloc_domains.push(AllocDomain {
                    id: gtt_dom,
                    name: format!("{name}_gtt"),
                    backing: uma_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: Some(gtt_bytes.min(total_ram)),
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: gtt_dom.0,
                });
                graph.compute_nodes.push(ComputeNode {
                    id: igpu_id,
                    name: name.clone(),
                    kind: ComputeKind::IntegratedGpu,
                    effective_tflops_fp16: 10.0,
                    effective_tops_int8: 20.0,
                    dispatch_overhead_us: 300.0,
                    max_power_watts: None,
                    contention_groups: InlineContentionGroups::from([mem_cg]),
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "sysfs_drm_gtt".to_owned(),
                    },
                });
                graph.mapping_aliases.push(MappingAlias {
                    compute: igpu_id,
                    domain: gtt_dom,
                    coherence: CoherenceMode::HardwareCoherent,
                    effective_bw_bytes_per_sec: bw,
                    fixed_latency_us: 0.3,
                });
                let link_id = LinkId(graph.links.len() as u32);
                graph.links.push(LinkEdge {
                    id: link_id,
                    name: format!("cpu_to_{name}_uma"),
                    src: host_dom,
                    dst: gtt_dom,
                    mechanism: TransferMechanism::ZeroCopyView,
                    coherence: CoherenceMode::HardwareCoherent,
                    eff_bw_bytes_per_sec: bw,
                    fixed_latency_us: 0.3,
                    min_efficient_bytes: 64,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::from([mem_cg]),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "sysfs_drm_gtt".to_owned(),
                    },
                });
            }
        }
    }

    // Discover NVMe character devices (/dev/ng*) — keep IoUringCmd unverified until runtime probe.
    if let Ok(entries) = fs::read_dir("/dev") {
        let names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        for ng in filter_nvme_char_devices(&names) {
            let bg_id = BackingGroupId(graph.backing_groups.len() as u32);
            let dom_id = AllocDomainId(graph.alloc_domains.len() as u32);
            let link_id = LinkId(graph.links.len() as u32);
            graph.backing_groups.push(BackingGroup {
                id: bg_id,
                name: ng.clone(),
                kind: BackingKind::Nvme,
                physical_bytes: 0,
                os_reserved_bytes: 0,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "dev_ng".to_owned(),
                },
            });
            graph.alloc_domains.push(AllocDomain {
                id: dom_id,
                name: format!("{ng}_direct"),
                backing: bg_id,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: false,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: dom_id.0,
            });
            graph.links.push(LinkEdge {
                id: link_id,
                name: format!("{ng}_uring_cmd"),
                src: dom_id,
                dst: host_dom,
                mechanism: TransferMechanism::IoUringCmd,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 5_000_000_000.0,
                fixed_latency_us: 65.0,
                min_efficient_bytes: 65536,
                max_queue_depth: 64,
                contention_groups: InlineContentionGroups::from([mem_cg]),
                supports_multi_hop: true,
                verified: false,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "dev_ng".to_owned(),
                },
            });
        }
    }

    // Check CXL region presence (unverified until runtime microbench).
    if Path::new("/sys/bus/cxl/devices").is_dir()
        && let Ok(entries) = fs::read_dir("/sys/bus/cxl/devices")
    {
        let names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        for region in filter_cxl_regions(&names) {
            let size = fs::read_to_string(format!("/sys/bus/cxl/devices/{region}/size"))
                .ok()
                .and_then(|s| {
                    let t = s.trim();
                    if let Some(hex) = t.strip_prefix("0x") {
                        u64::from_str_radix(hex, 16).ok()
                    } else {
                        t.parse::<u64>().ok()
                    }
                })
                .unwrap_or(0);
            if size > 0 {
                let bg_id = BackingGroupId(graph.backing_groups.len() as u32);
                graph.backing_groups.push(BackingGroup {
                    id: bg_id,
                    name: format!("cxl_{region}"),
                    kind: BackingKind::CxlType3,
                    physical_bytes: size,
                    os_reserved_bytes: 0,
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "sysfs_cxl".to_owned(),
                    },
                });
            }
        }
    }

    graph
}
