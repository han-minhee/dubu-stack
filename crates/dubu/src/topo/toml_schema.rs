use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::topo::ids::{
    AllocDomainId, BackingGroupId, ContentionGroupId, InlineContentionGroups, LinkId,
};
use crate::topo::model::{
    AllocDomain, BackingGroup, BackingKind, CoherenceMode, ContentionGroup, ContentionKind,
    LinkEdge, ProvenanceTag, ResourceGraph, TopoError, TransferMechanism,
};

const GB_DECIMAL: f64 = 1_000_000_000.0;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TopologyPolicies {
    pub fast_path_uma_elide_copies: bool,
    pub prefill_kv_write_path: String,
    pub decode_prefetch_mode: String,
    pub npu_prefill_min_tokens: u32,
    pub npu_decode_enabled: bool,
    pub decode_itl_p99_target_ms: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawBackingGroup {
    kind: BackingKind,
    physical_bytes: u64,
    #[serde(default)]
    os_reserved_bytes: u64,
    endurance_budget_gb_per_day: Option<f64>,
    #[serde(default)]
    allocatable_subregions: bool,
    fast_interleaved_bytes: Option<u64>,
    #[serde(default)]
    slow_tail_bytes: u64,
    provenance: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawAllocDomain {
    backing: String,
    #[serde(default = "default_alignment")]
    alignment_bytes: u64,
    domain_cap_bytes: Option<u64>,
    #[serde(default)]
    pinned_dma_capable: bool,
    #[serde(default)]
    direct_io_capable: bool,
    #[serde(default)]
    supports_inline_bypass: bool,
    #[serde(default)]
    virtual_addr_space: u32,
}

fn default_alignment() -> u64 {
    4096
}

#[derive(Debug, Clone, Deserialize)]
struct RawContentionGroup {
    kind: ContentionKind,
    agg_bw_gb_per_sec: f64,
    max_power_watts: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawLinkEdge {
    src: String,
    dst: String,
    mechanism: TransferMechanism,
    #[serde(default = "default_coherence")]
    coherence: CoherenceMode,
    eff_bw_gb_per_sec: f64,
    #[serde(default)]
    fixed_latency_us: f64,
    #[serde(default)]
    min_efficient_bytes: u64,
    #[serde(default = "default_qd")]
    max_queue_depth: u16,
    #[serde(default)]
    contention_groups: Vec<String>,
    #[serde(default)]
    supports_multi_hop: bool,
    #[serde(default = "default_true")]
    verified: bool,
    provenance: Option<String>,
}

fn default_coherence() -> CoherenceMode {
    CoherenceMode::NoneExplicitCopyOnly
}

fn default_qd() -> u16 {
    32
}

fn default_true() -> bool {
    true
}

/// Declarative TOML topology schema aligned with RFC Section D.9.
#[derive(Debug, Clone, Deserialize)]
pub struct TopologyFileConfig {
    pub schema_version: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    backing_groups: BTreeMap<String, RawBackingGroup>,
    #[serde(default)]
    alloc_domains: BTreeMap<String, RawAllocDomain>,
    #[serde(default)]
    contention_groups: BTreeMap<String, RawContentionGroup>,
    #[serde(default)]
    links: BTreeMap<String, RawLinkEdge>,
    #[serde(default)]
    pub policies: TopologyPolicies,
}

fn default_mode() -> String {
    "physical".to_owned()
}

fn parse_provenance(raw: Option<&str>) -> Result<ProvenanceTag, TopoError> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("vendor_spec") => Ok(ProvenanceTag::VendorSpec),
        Some("os_discovery") => Ok(ProvenanceTag::OsDiscovery {
            source: "toml".to_owned(),
        }),
        Some("simulated") => Ok(ProvenanceTag::Simulated {
            seed: 0,
            model_ver: 1,
        }),
        Some(other) => Err(TopoError::InvalidConfig(format!(
            "unsupported provenance tag '{other}' (expected vendor_spec, os_discovery, or simulated)"
        ))),
    }
}

/// Parse an RFC Section D.9 TOML topology document into a [`ResourceGraph`] and [`TopologyPolicies`].
///
/// When `mode == "physical_with_sim_overlay_disabled"`, simulated backing groups (and any
/// domains/links referencing them) are quarantined and omitted cleanly from the returned graph.
pub fn parse_topology_toml(input: &str) -> Result<(ResourceGraph, TopologyPolicies), TopoError> {
    let cfg: TopologyFileConfig =
        toml::from_str(input).map_err(|e| TopoError::InvalidConfig(e.to_string()))?;
    let quarantine_sim = cfg.mode == "physical_with_sim_overlay_disabled";
    let allow_sim = cfg.mode == "simulation";

    let mut graph = ResourceGraph::new();
    let mut bg_ids: BTreeMap<String, BackingGroupId> = BTreeMap::new();
    let mut quarantined_bgs = std::collections::BTreeSet::new();
    for (name, raw) in &cfg.backing_groups {
        let prov = parse_provenance(raw.provenance.as_deref())?;
        if prov.is_simulated() && quarantine_sim {
            quarantined_bgs.insert(name.clone());
            continue;
        }
        let id = BackingGroupId(graph.backing_groups.len() as u32);
        let endurance_budget_bytes_per_day = raw.endurance_budget_gb_per_day.and_then(|gb| {
            if gb.is_finite() && gb >= 0.0 {
                Some((gb * GB_DECIMAL) as u64)
            } else {
                None
            }
        });
        graph.backing_groups.push(BackingGroup {
            id,
            name: name.clone(),
            kind: raw.kind,
            physical_bytes: raw.physical_bytes,
            os_reserved_bytes: raw.os_reserved_bytes,
            endurance_budget_bytes_per_day,
            allocatable_subregions: raw.allocatable_subregions,
            fast_interleaved_bytes: raw.fast_interleaved_bytes,
            slow_tail_bytes: raw.slow_tail_bytes,
            provenance: prov,
        });
        bg_ids.insert(name.clone(), id);
    }

    let mut cg_ids: BTreeMap<String, ContentionGroupId> = BTreeMap::new();
    for (name, raw) in &cfg.contention_groups {
        let id = ContentionGroupId(graph.contention_groups.len() as u32);
        graph.contention_groups.push(ContentionGroup {
            id,
            name: name.clone(),
            kind: raw.kind,
            agg_bw_bytes_per_sec: raw.agg_bw_gb_per_sec * GB_DECIMAL,
            max_power_watts: raw.max_power_watts,
            active_load_ewma: 0.0,
        });
        cg_ids.insert(name.clone(), id);
    }

    let mut dom_ids: BTreeMap<String, AllocDomainId> = BTreeMap::new();
    let mut quarantined_doms = std::collections::BTreeSet::new();
    for (name, raw) in &cfg.alloc_domains {
        if quarantined_bgs.contains(&raw.backing) {
            quarantined_doms.insert(name.clone());
            continue;
        }
        let Some(&backing) = bg_ids.get(&raw.backing) else {
            return Err(TopoError::InvalidConfig(format!(
                "alloc_domain '{name}' references unknown backing_group '{}'",
                raw.backing
            )));
        };
        let id = AllocDomainId(graph.alloc_domains.len() as u32);
        graph.alloc_domains.push(AllocDomain {
            id,
            name: name.clone(),
            backing,
            alignment_bytes: raw.alignment_bytes,
            domain_cap_bytes: raw.domain_cap_bytes,
            pinned_dma_capable: raw.pinned_dma_capable,
            direct_io_capable: raw.direct_io_capable,
            supports_inline_bypass: raw.supports_inline_bypass,
            virtual_addr_space: raw.virtual_addr_space,
        });
        dom_ids.insert(name.clone(), id);
    }

    for (name, raw) in &cfg.links {
        let prov = parse_provenance(raw.provenance.as_deref())?;
        if (prov.is_simulated() && quarantine_sim)
            || quarantined_doms.contains(&raw.src)
            || quarantined_doms.contains(&raw.dst)
        {
            continue;
        }
        let Some(&src) = dom_ids.get(&raw.src) else {
            return Err(TopoError::InvalidConfig(format!(
                "link '{name}' references unknown src alloc_domain '{}'",
                raw.src
            )));
        };
        let Some(&dst) = dom_ids.get(&raw.dst) else {
            return Err(TopoError::InvalidConfig(format!(
                "link '{name}' references unknown dst alloc_domain '{}'",
                raw.dst
            )));
        };
        let mut cgs = InlineContentionGroups::new();
        for cg_name in &raw.contention_groups {
            let Some(&cg_id) = cg_ids.get(cg_name) else {
                return Err(TopoError::InvalidConfig(format!(
                    "link '{name}' references unknown contention_group '{cg_name}'"
                )));
            };
            cgs.push(cg_id)?;
        }
        let id = LinkId(graph.links.len() as u32);
        graph.links.push(LinkEdge {
            id,
            name: name.clone(),
            src,
            dst,
            mechanism: raw.mechanism,
            coherence: raw.coherence,
            eff_bw_bytes_per_sec: raw.eff_bw_gb_per_sec * GB_DECIMAL,
            fixed_latency_us: raw.fixed_latency_us,
            min_efficient_bytes: raw.min_efficient_bytes,
            max_queue_depth: raw.max_queue_depth,
            contention_groups: cgs,
            supports_multi_hop: raw.supports_multi_hop,
            verified: raw.verified,
            provenance: prov,
        });
    }

    graph.validate(allow_sim)?;
    Ok((graph, cfg.policies))
}
