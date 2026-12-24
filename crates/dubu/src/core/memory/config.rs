//! Declarative `[memory]` / `[[memory.tiers]]` configuration bridged onto `crate::topo::ResourceGraph`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::topo::{
    AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, CoherenceMode,
    ComputeKind, ContentionGroup, ContentionGroupId, ContentionKind, InlineContentionGroups,
    LinkEdge, LinkId, ProvenanceTag, ResourceGraph, TransferMechanism, parse_topology_toml,
};
use serde::{Deserialize, Serialize};

use super::topology::MemoryTopology;
use crate::core::dtype::{CoreError, Result};
use crate::core::ssd::SsdOffloadConfig;

const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: u64 = 1024 * 1024;
const GB_DEC: f64 = 1_000_000_000.0;

/// Policy governing how workloads spill across resolved memory and storage tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryTierPolicy {
    /// Selects `FastZoneFirst` when asymmetrical slow RAM is present, otherwise `Waterfall`.
    #[default]
    Auto,
    /// Fill tiers strictly fastest-to-slowest across volatile and storage tiers.
    Waterfall,
    /// Protect the fast interleaved RAM zone for hot weights/KV; offload large tables to storage first.
    FastZoneFirst,
    /// Never offload to non-volatile storage tiers automatically.
    VolatileOnly,
}

impl MemoryTierPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Ok(Self::Auto),
            "waterfall" => Ok(Self::Waterfall),
            "fast-zone-first" | "fast-first" => Ok(Self::FastZoneFirst),
            "volatile-only" | "ram-only" => Ok(Self::VolatileOnly),
            other => Err(CoreError::CacheError(format!(
                "unsupported memory.policy '{other}' (expected auto, waterfall, fast-zone-first, or volatile-only)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Waterfall => "waterfall",
            Self::FastZoneFirst => "fast-zone-first",
            Self::VolatileOnly => "volatile-only",
        }
    }
}

/// Spillable memory or storage tier class declared under `[[memory.tiers]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpillTierKind {
    SlowRam,
    #[default]
    NvmeSsd,
    SataSsd,
    Hdd,
    Custom,
}

impl SpillTierKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "slow-ram" | "tail-ram" | "single-channel-ram" | "ram" => Ok(Self::SlowRam),
            "nvme-ssd" | "nvme" | "ssd" => Ok(Self::NvmeSsd),
            "sata-ssd" | "sata" => Ok(Self::SataSsd),
            "hdd" | "disk" => Ok(Self::Hdd),
            "custom" => Ok(Self::Custom),
            other => Err(CoreError::CacheError(format!(
                "unsupported spill tier kind '{other}' (expected slow-ram, nvme-ssd, sata-ssd, hdd, or custom)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlowRam => "slow-ram",
            Self::NvmeSsd => "nvme-ssd",
            Self::SataSsd => "sata-ssd",
            Self::Hdd => "hdd",
            Self::Custom => "custom",
        }
    }

    pub const fn is_volatile(self) -> bool {
        matches!(self, Self::SlowRam)
    }

    pub const fn to_backing_kind(self) -> BackingKind {
        match self {
            Self::SlowRam => BackingKind::DdrNuma,
            Self::NvmeSsd | Self::Custom => BackingKind::Nvme,
            Self::SataSsd => BackingKind::Sata,
            Self::Hdd => BackingKind::Hdd,
        }
    }

    pub const fn default_bandwidth_gbs(self) -> f64 {
        match self {
            Self::SlowRam => 45.0,
            Self::NvmeSsd => 7.0,
            Self::SataSsd => 0.55,
            Self::Hdd => 0.2,
            Self::Custom => 1.0,
        }
    }

    pub const fn default_latency_us(self) -> f64 {
        match self {
            Self::SlowRam => 0.15,
            Self::NvmeSsd => 25.0,
            Self::SataSsd => 120.0,
            Self::Hdd => 8000.0,
            Self::Custom => 500.0,
        }
    }

    pub const fn default_access(self) -> SpillAccessPath {
        match self {
            Self::SlowRam => SpillAccessPath::HostStaged,
            Self::NvmeSsd | Self::SataSsd => SpillAccessPath::DirectBlockIo,
            Self::Hdd => SpillAccessPath::Unimplemented,
            Self::Custom => SpillAccessPath::BufferedFileIo,
        }
    }
}

/// Runtime data-access path for a [`SpillTierConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpillAccessPath {
    HostStaged,
    DirectBlockIo,
    BufferedFileIo,
    Unimplemented,
}

impl SpillAccessPath {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "host-staged" | "ram" => Ok(Self::HostStaged),
            "direct-block-io" | "direct-io" | "direct" => Ok(Self::DirectBlockIo),
            "buffered-file-io" | "buffered" | "file" => Ok(Self::BufferedFileIo),
            "unimplemented" | "stub" => Ok(Self::Unimplemented),
            other => Err(CoreError::CacheError(format!(
                "unsupported spill access path '{other}' (expected host-staged, direct-block-io, buffered-file-io, or unimplemented)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostStaged => "host-staged",
            Self::DirectBlockIo => "direct-block-io",
            Self::BufferedFileIo => "buffered-file-io",
            Self::Unimplemented => "unimplemented",
        }
    }

    pub const fn is_implemented(self) -> bool {
        !matches!(self, Self::Unimplemented)
    }
}

/// Declarative spill tier entry under `[[memory.tiers]]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpillTierConfig {
    pub id: String,
    pub kind: SpillTierKind,
    pub access: Option<SpillAccessPath>,
    pub capacity_gib: Option<f64>,
    pub bandwidth_gbs: Option<f64>,
    pub latency_us: Option<f64>,
    pub path: Option<PathBuf>,
    pub cache_mb: Option<u64>,
    pub io_threads: Option<usize>,
    pub direct_io: Option<bool>,
    /// Optional daily write endurance budget in decimal GB (Gandalf wear guard).
    pub daily_tbw_budget_gb: Option<f64>,
    pub enabled: Option<bool>,
}

impl SpillTierConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    pub fn effective_access(&self) -> SpillAccessPath {
        self.access.unwrap_or_else(|| self.kind.default_access())
    }

    pub fn effective_capacity_bytes(&self) -> u64 {
        self.capacity_gib
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| (g * GIB_F) as u64)
            .or_else(|| self.cache_mb.map(|mb| mb.saturating_mul(MIB)))
            .unwrap_or(0)
    }

    pub fn effective_bandwidth_gbs(&self) -> f64 {
        self.bandwidth_gbs
            .filter(|b| b.is_finite() && *b > 0.0)
            .unwrap_or_else(|| self.kind.default_bandwidth_gbs())
    }

    pub fn effective_latency_us(&self) -> f64 {
        self.latency_us
            .filter(|l| l.is_finite() && *l >= 0.0)
            .unwrap_or_else(|| self.kind.default_latency_us())
    }

    pub fn effective_tbw_budget_bytes(&self) -> Option<u64> {
        self.daily_tbw_budget_gb
            .filter(|gb| gb.is_finite() && *gb > 0.0)
            .map(|gb| (gb * GB_DEC) as u64)
    }
}

/// Declarative configuration for `[memory]` and `[[memory.tiers]]`, bridged onto
/// [`crate::topo::ResourceGraph`] and `crate::kv::PagedKvCache::with_spill_tiers`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryTiersConfig {
    pub auto_detect: bool,
    pub policy: MemoryTierPolicy,
    pub channels: Option<String>,
    pub gpu_heap_cap_gb: Option<f64>,
    /// Optional RFC Section D.9 topology TOML file replacing host discovery.
    pub topology_file: Option<PathBuf>,
    pub tiers: Vec<SpillTierConfig>,
}

impl Default for MemoryTiersConfig {
    fn default() -> Self {
        Self {
            auto_detect: true,
            policy: MemoryTierPolicy::Auto,
            channels: None,
            gpu_heap_cap_gb: None,
            topology_file: None,
            tiers: Vec::new(),
        }
    }
}

impl MemoryTiersConfig {
    pub fn validate(&self) -> Result<()> {
        if let Some(gb) = self.gpu_heap_cap_gb
            && (!gb.is_finite() || gb <= 0.0)
        {
            return Err(CoreError::CacheError(format!(
                "memory.gpu_heap_cap_gb ({gb}) must be finite and > 0"
            )));
        }
        let mut seen_ids = BTreeSet::new();
        for entry in &self.tiers {
            let id = entry.id.trim();
            if id.is_empty() {
                return Err(CoreError::CacheError(
                    "memory.tiers[].id must not be empty".into(),
                ));
            }
            if !seen_ids.insert(id.to_owned()) {
                return Err(CoreError::CacheError(format!(
                    "duplicate memory.tiers[].id '{id}'"
                )));
            }
            if let Some(gib) = entry.capacity_gib
                && (!gib.is_finite() || gib <= 0.0)
            {
                return Err(CoreError::CacheError(format!(
                    "memory.tiers[{id}].capacity_gib ({gib}) must be finite and > 0"
                )));
            }
            if let Some(bw) = entry.bandwidth_gbs
                && (!bw.is_finite() || bw <= 0.0)
            {
                return Err(CoreError::CacheError(format!(
                    "memory.tiers[{id}].bandwidth_gbs ({bw}) must be finite and > 0"
                )));
            }
            if let Some(lat) = entry.latency_us
                && (!lat.is_finite() || lat < 0.0)
            {
                return Err(CoreError::CacheError(format!(
                    "memory.tiers[{id}].latency_us ({lat}) must be finite and >= 0"
                )));
            }
            if let Some(tbw) = entry.daily_tbw_budget_gb
                && (!tbw.is_finite() || tbw <= 0.0)
            {
                return Err(CoreError::CacheError(format!(
                    "memory.tiers[{id}].daily_tbw_budget_gb ({tbw}) must be finite and > 0"
                )));
            }
            if let Some(threads) = entry.io_threads
                && !(1..=16).contains(&threads)
            {
                return Err(CoreError::CacheError(format!(
                    "memory.tiers[{id}].io_threads ({threads}) must be within 1..=16"
                )));
            }
        }
        if !self.auto_detect && !self.tiers.iter().any(SpillTierConfig::is_enabled) {
            return Err(CoreError::CacheError(
                "memory.auto_detect=false requires at least one enabled entry in [[memory.tiers]]"
                    .into(),
            ));
        }
        Ok(())
    }

    pub fn effective_policy(&self, topo: &MemoryTopology) -> MemoryTierPolicy {
        match self.policy {
            MemoryTierPolicy::Auto => {
                if topo.is_asymmetrical {
                    MemoryTierPolicy::FastZoneFirst
                } else {
                    MemoryTierPolicy::Waterfall
                }
            }
            explicit => explicit,
        }
    }

    pub fn effective_gpu_heap_cap_bytes(&self) -> Option<u64> {
        self.gpu_heap_cap_gb
            .filter(|gb| gb.is_finite() && *gb > 0.0)
            .map(|gb| (gb * GIB_F) as u64)
    }

    /// Return enabled configured spill tiers, or synthesize a single `nvme-ssd` tier from
    /// `ssd.kv_spill_dir` / `ssd.kv_spill_max_bytes` when no non-volatile tier was declared.
    pub fn resolved_spill_tiers(&self, ssd: &SsdOffloadConfig) -> Vec<SpillTierConfig> {
        let mut out: Vec<SpillTierConfig> = self
            .tiers
            .iter()
            .filter(|t| t.is_enabled())
            .cloned()
            .collect();
        let has_storage_tier = out.iter().any(|t| !t.kind.is_volatile());
        if !has_storage_tier
            && self.policy != MemoryTierPolicy::VolatileOnly
            && let Some(dir) = &ssd.kv_spill_dir
            && ssd.kv_spill_max_bytes > 0
        {
            out.push(SpillTierConfig {
                id: "nvme-ssd".to_owned(),
                kind: SpillTierKind::NvmeSsd,
                access: Some(if ssd.use_direct_io {
                    SpillAccessPath::DirectBlockIo
                } else {
                    SpillAccessPath::BufferedFileIo
                }),
                capacity_gib: Some(ssd.kv_spill_max_bytes as f64 / GIB_F),
                bandwidth_gbs: None,
                latency_us: None,
                path: Some(dir.clone()),
                cache_mb: None,
                io_threads: Some(ssd.effective_io_threads()),
                direct_io: Some(ssd.use_direct_io),
                daily_tbw_budget_gb: None,
                enabled: Some(true),
            });
        }
        out
    }
}

/// Apply `[memory]` and `[[memory.tiers]]` declarations onto a physical [`ResourceGraph`].
///
/// `ResourceGraph` remains the single source of truth for backing pools, alias deduplication,
/// contention groups, and verified transfer links.
pub fn apply_memory_config_to_graph(
    graph: &mut ResourceGraph,
    mem: &MemoryTiersConfig,
    ssd: &SsdOffloadConfig,
) -> Result<()> {
    mem.validate()?;
    if let Some(path) = &mem.topology_file {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            CoreError::CacheError(format!("read topology_file {}: {e}", path.display()))
        })?;
        let (parsed, _policies) = parse_topology_toml(&raw).map_err(|e| {
            CoreError::CacheError(format!("parse topology_file {}: {e}", path.display()))
        })?;
        parsed.validate(false).map_err(|e| {
            CoreError::CacheError(format!("validate topology_file {}: {e}", path.display()))
        })?;
        *graph = parsed;
    }

    if let Some(cap) = mem.effective_gpu_heap_cap_bytes() {
        let gpu_domains: Vec<AllocDomainId> = graph
            .mapping_aliases
            .iter()
            .filter(|a| {
                graph.compute_node(a.compute).is_some_and(|n| {
                    matches!(
                        n.kind,
                        ComputeKind::DiscreteGpu | ComputeKind::IntegratedGpu
                    )
                })
            })
            .map(|a| a.domain)
            .collect();
        for dom_id in gpu_domains {
            let backing_usable = graph
                .alloc_domain(dom_id)
                .and_then(|d| graph.backing_group(d.backing))
                .map(BackingGroup::usable_bytes);
            if let Some(dom) = graph.alloc_domains.iter_mut().find(|d| d.id == dom_id) {
                let bounded = backing_usable.map_or(cap, |u| cap.min(u));
                dom.domain_cap_bytes =
                    Some(dom.domain_cap_bytes.map_or(bounded, |c| c.min(bounded)));
            }
        }
    }

    let host_domain = graph
        .alloc_domains
        .iter()
        .find(|d| {
            graph
                .backing_group(d.backing)
                .is_some_and(|b| matches!(b.kind, BackingKind::LpddrUma | BackingKind::DdrNuma))
        })
        .or_else(|| graph.alloc_domains.first())
        .map(|d| d.id);

    for tier in mem.resolved_spill_tiers(ssd) {
        if tier.kind.is_volatile() {
            continue;
        }
        let cap_bytes = tier.effective_capacity_bytes();
        if cap_bytes == 0 {
            continue;
        }
        let existing_bg = graph.backing_groups.iter().any(|b| b.name == tier.id);
        if existing_bg {
            continue;
        }
        let next_bg = BackingGroupId(
            graph
                .backing_groups
                .iter()
                .map(|b| b.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );
        let next_dom = AllocDomainId(
            graph
                .alloc_domains
                .iter()
                .map(|d| d.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );
        let next_cg = ContentionGroupId(
            graph
                .contention_groups
                .iter()
                .map(|c| c.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );
        let next_link = LinkId(
            graph
                .links
                .iter()
                .map(|l| l.id.0)
                .max()
                .map_or(0, |m| m + 1),
        );

        let bw_bps = tier.effective_bandwidth_gbs() * 1.0e9;
        let lat_us = tier.effective_latency_us();
        let access = tier.effective_access();
        let direct_io = access == SpillAccessPath::DirectBlockIo && tier.direct_io.unwrap_or(true);
        let prov = ProvenanceTag::OsDiscovery {
            source: "dubu_config_memory_tier".to_owned(),
        };

        graph.backing_groups.push(BackingGroup {
            id: next_bg,
            name: tier.id.clone(),
            kind: tier.kind.to_backing_kind(),
            physical_bytes: cap_bytes,
            os_reserved_bytes: 0,
            endurance_budget_bytes_per_day: tier.effective_tbw_budget_bytes(),
            allocatable_subregions: true,
            fast_interleaved_bytes: None,
            slow_tail_bytes: 0,
            provenance: prov.clone(),
        });
        graph.alloc_domains.push(AllocDomain {
            id: next_dom,
            name: format!("{}-domain", tier.id),
            backing: next_bg,
            alignment_bytes: 4096,
            domain_cap_bytes: Some(cap_bytes),
            pinned_dma_capable: false,
            direct_io_capable: direct_io,
            supports_inline_bypass: direct_io,
            virtual_addr_space: next_dom.0,
        });
        graph.contention_groups.push(ContentionGroup {
            id: next_cg,
            name: format!("{}-ctrl", tier.id),
            kind: ContentionKind::NvmeCtrl,
            agg_bw_bytes_per_sec: bw_bps,
            max_power_watts: None,
            active_load_ewma: 0.0,
        });
        if let Some(host_dom) = host_domain {
            let mut cgs = InlineContentionGroups::new();
            let _ = cgs.push(next_cg);
            graph.links.push(LinkEdge {
                id: next_link,
                name: format!("{}-to-host", tier.id),
                src: next_dom,
                dst: host_dom,
                mechanism: if direct_io {
                    TransferMechanism::IoUringCmd
                } else {
                    TransferMechanism::Dma
                },
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: bw_bps,
                fixed_latency_us: lat_us,
                min_efficient_bytes: 4096,
                max_queue_depth: tier.io_threads.unwrap_or(4).clamp(1, 64) as u16,
                contention_groups: cgs,
                supports_multi_hop: false,
                verified: access.is_implemented(),
                provenance: prov,
            });
        }
    }
    Ok(())
}
