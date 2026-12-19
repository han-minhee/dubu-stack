use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dubu_core::{MemoryTopology, UmaMemoryBudget};
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_ops::{
    CatalogModelEntry, DEFAULT_HF_ENDPOINT, DEFAULT_HF_REPO, DEFAULT_HF_REVISION, DubuPaths,
    HubConfig, ModelRegistry, hub::built_in_starter_entry, load_selected_catalog_local,
    recommend_model, resolve_selected_hub,
};
use serde::{Deserialize, Serialize};

use crate::server_client::LiveModelInfo;

const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct HardwareSnapshot {
    pub os: String,
    pub arch: String,
    pub adapter: String,
    pub backend: String,
    pub unified_memory: bool,
    pub total_ram_gib: f64,
    pub allocatable_gib: f64,
    pub reserve_gib: f64,
    pub peak_bandwidth_gbs: f64,
    pub size_tier: String,
    pub npu_ready: bool,
    pub npu_device: String,
    pub npu_tops: f64,
    pub usb4_links: usize,
}

impl Default for HardwareSnapshot {
    fn default() -> Self {
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            adapter: "CPU / fallback".to_owned(),
            backend: "cpu".to_owned(),
            unified_memory: true,
            total_ram_gib: 0.0,
            allocatable_gib: 0.0,
            reserve_gib: 0.0,
            peak_bandwidth_gbs: 0.0,
            size_tier: "unknown".to_owned(),
            npu_ready: false,
            npu_device: "none".to_owned(),
            npu_tops: 0.0,
            usb4_links: 0,
        }
    }
}

pub(crate) fn probe_hardware_snapshot_with_device(dev: Option<&UmaDevice>) -> HardwareSnapshot {
    let topo = MemoryTopology::detect();
    let budget = UmaMemoryBudget::for_topology(&topo);
    let total_ram_gib = topo.total_reported_bytes as f64 / GIB_F;
    let allocatable_gib = budget.allocatable_bytes() as f64 / GIB_F;
    let reserve_gib = budget.reserve_bytes as f64 / GIB_F;

    let (adapter, backend, unified_memory, peak_bandwidth_gbs, size_tier) = match dev {
        Some(dev) => {
            let plan = dev.compute_plan(topo.total_reported_bytes);
            let bw = if dev.profile.estimated_bandwidth_gbs > 0.0 {
                dev.profile.estimated_bandwidth_gbs
            } else {
                topo.peak_interleaved_bandwidth_gbs
            };
            (
                dev.profile.name.clone(),
                dev.profile.backend_name.clone(),
                dev.profile.unified_memory,
                bw,
                plan.size_profile.to_owned(),
            )
        }
        None => (
            "CPU / fallback".to_owned(),
            "cpu".to_owned(),
            true,
            topo.peak_interleaved_bandwidth_gbs,
            infer_size_tier(allocatable_gib),
        ),
    };

    let npu = dubu_npu::probe_npu();
    let npu_deps = dubu_npu::check_npu_dependencies();
    let usb4_links = dubu_dist::net::discover_usb4_interfaces().len();

    HardwareSnapshot {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        adapter,
        backend,
        unified_memory,
        total_ram_gib,
        allocatable_gib,
        reserve_gib,
        peak_bandwidth_gbs,
        size_tier,
        npu_ready: npu.available && npu_deps.ready,
        npu_device: if npu.available {
            npu.device_name
        } else {
            "none".to_owned()
        },
        npu_tops: if npu.available {
            npu.estimated_tops
        } else {
            0.0
        },
        usb4_links,
    }
}

pub(crate) fn probe_hardware_snapshot(backend_arg: &str) -> HardwareSnapshot {
    let dev = BackendPreference::parse(backend_arg)
        .and_then(UmaDevice::init)
        .ok();
    probe_hardware_snapshot_with_device(dev.as_ref())
}

fn infer_size_tier(allocatable_gib: f64) -> String {
    if allocatable_gib >= 160.0 {
        "180gb".to_owned()
    } else if allocatable_gib >= 88.0 {
        "100gb".to_owned()
    } else if allocatable_gib >= 50.0 {
        "56gb".to_owned()
    } else if allocatable_gib >= 24.0 {
        "28gb".to_owned()
    } else {
        "20gb".to_owned()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum FitVerdict {
    FitsInUma,
    StreamsFromSsd { uma_gib: f64, ssd_gib: f64 },
    DoesNotFit { deficit_gib: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModelAssessment {
    pub id: String,
    pub kind: String,
    pub size_gib: Option<f64>,
    pub context: Option<usize>,
    pub verdict: FitVerdict,
    pub placement_label: String,
    pub est_decode_tok_s: Option<f64>,
    pub weights_gib: f64,
    pub kv_est_gib: f64,
    pub overhead_gib: f64,
    pub source: String,
    pub installed: bool,
    pub loaded: bool,
    pub recommended: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_path: Option<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assess_model(
    hw: &HardwareSnapshot,
    id: impl Into<String>,
    kind: impl Into<String>,
    size_gib: Option<f64>,
    context: Option<usize>,
    source: impl Into<String>,
    installed: bool,
    loaded: bool,
    recommended: bool,
    primary_path: Option<PathBuf>,
) -> ModelAssessment {
    let id = id.into();
    let kind = kind.into();
    let source = source.into();
    let weights_gib = size_gib.unwrap_or(0.0).max(0.0);
    let ctx_tokens = context.unwrap_or(4096) as f64;
    let model_scale = (weights_gib / 18.0).clamp(0.15, 2.5);
    let kv_est_gib = (ctx_tokens / 4096.0) * 0.12 * model_scale;
    let overhead_gib = if weights_gib > 0.0 {
        (weights_gib * 0.05).clamp(0.4, 2.0)
    } else {
        0.5
    };
    let required_total = weights_gib + kv_est_gib + overhead_gib;
    let ssd_floor = (weights_gib * 0.35 + kv_est_gib + overhead_gib).max(2.0);
    let avail = hw.allocatable_gib.max(0.0);

    let (verdict, placement_label, est_decode_tok_s) = if weights_gib <= 0.0 {
        (FitVerdict::FitsInUma, "Unknown size".to_owned(), None)
    } else if required_total <= avail {
        let speed = if hw.peak_bandwidth_gbs > 0.0 {
            Some((hw.peak_bandwidth_gbs * 0.65) / weights_gib)
        } else {
            None
        };
        (FitVerdict::FitsInUma, "Fits in UMA".to_owned(), speed)
    } else if avail >= ssd_floor {
        let uma_gib = (avail - kv_est_gib - overhead_gib).max(0.0);
        let ssd_gib = (weights_gib - uma_gib).max(0.0);
        let residency = (uma_gib / weights_gib).clamp(0.15, 1.0);
        let speed = if hw.peak_bandwidth_gbs > 0.0 {
            Some(((hw.peak_bandwidth_gbs * 0.65) / weights_gib) * residency * 0.55)
        } else {
            None
        };
        (
            FitVerdict::StreamsFromSsd { uma_gib, ssd_gib },
            format!("Streams from SSD ({ssd_gib:.1} GiB)"),
            speed,
        )
    } else {
        let deficit_gib = (ssd_floor - avail).max(0.1);
        (
            FitVerdict::DoesNotFit { deficit_gib },
            format!("Needs +{deficit_gib:.1} GiB"),
            None,
        )
    };

    ModelAssessment {
        id,
        kind,
        size_gib,
        context,
        verdict,
        placement_label,
        est_decode_tok_s,
        weights_gib,
        kv_est_gib,
        overhead_gib,
        source,
        installed,
        loaded,
        recommended,
        primary_path,
    }
}

pub(crate) fn assess_catalog_entries(
    hw: &HardwareSnapshot,
    catalog_entries: &[CatalogModelEntry],
    live_models: &[LiveModelInfo],
    generation_only_catalog: bool,
) -> Vec<ModelAssessment> {
    let paths = DubuPaths::resolve();
    let registry = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    let mut catalog: Vec<CatalogModelEntry> = catalog_entries
        .iter()
        .filter(|e| !generation_only_catalog || e.kind == "generation")
        .cloned()
        .collect();
    if catalog.is_empty()
        && (!generation_only_catalog || (registry.models.is_empty() && live_models.is_empty()))
    {
        catalog.push(built_in_starter_entry());
    }
    let rec = recommend_model(hw.allocatable_gib, &catalog);
    let loaded_ids: BTreeMap<String, bool> = live_models
        .iter()
        .map(|m| (m.id.clone(), m.state == "loaded"))
        .collect();

    let mut by_id: BTreeMap<String, ModelAssessment> = BTreeMap::new();

    for entry in &catalog {
        let installed = registry.models.get(&entry.id);
        let size_gib = installed
            .map(|m| m.total_bytes as f64 / GIB_F)
            .or(entry.approx_gib);
        let source = entry
            .files
            .first()
            .and_then(|f| f.repo.clone())
            .or_else(|| installed.map(|m| m.repo.clone()))
            .unwrap_or_else(|| dubu_ops::DEFAULT_HF_REPO.to_owned());
        let is_loaded = loaded_ids.get(&entry.id).copied().unwrap_or(false);
        let assessment = assess_model(
            hw,
            entry.id.clone(),
            entry.kind.clone(),
            size_gib,
            installed.and_then(|m| m.context).or(entry.context),
            source,
            installed.is_some(),
            is_loaded,
            entry.id == rec.recommended,
            installed.map(|m| m.primary_path.clone()),
        );
        by_id.insert(entry.id.clone(), assessment);
    }

    for (id, installed) in &registry.models {
        if by_id.contains_key(id) {
            continue;
        }
        let is_loaded = loaded_ids.get(id).copied().unwrap_or(false);
        let assessment = assess_model(
            hw,
            id.clone(),
            "generation",
            Some(installed.total_bytes as f64 / GIB_F),
            installed.context,
            installed.repo.clone(),
            true,
            is_loaded,
            id == &rec.recommended,
            Some(installed.primary_path.clone()),
        );
        by_id.insert(id.clone(), assessment);
    }

    for live in live_models {
        if by_id.contains_key(&live.id) {
            continue;
        }
        by_id.insert(
            live.id.clone(),
            assess_model(
                hw,
                live.id.clone(),
                "generation",
                None,
                (live.context_length > 0).then_some(live.context_length),
                "server",
                false,
                live.state == "loaded",
                false,
                None,
            ),
        );
    }

    let mut out: Vec<ModelAssessment> = by_id.into_values().collect();
    out.sort_by(|a, b| {
        let rank = |m: &ModelAssessment| -> u8 {
            if m.loaded {
                0
            } else if m.recommended {
                1
            } else if m.installed {
                2
            } else {
                match m.verdict {
                    FitVerdict::FitsInUma => 3,
                    FitVerdict::StreamsFromSsd { .. } => 4,
                    FitVerdict::DoesNotFit { .. } => 5,
                }
            }
        };
        rank(a).cmp(&rank(b)).then_with(|| a.id.cmp(&b.id))
    });
    out
}

fn selected_catalog_entries(catalog_dir: Option<&Path>) -> Vec<CatalogModelEntry> {
    let paths = DubuPaths::resolve();
    let hub = resolve_selected_hub(&paths, None, None).unwrap_or_else(|_| HubConfig {
        repo: DEFAULT_HF_REPO.to_owned(),
        revision: DEFAULT_HF_REVISION.to_owned(),
        endpoint: DEFAULT_HF_ENDPOINT.to_owned(),
        token: None,
    });
    load_selected_catalog_local(&paths, catalog_dir, &hub).entries
}

pub(crate) fn collect_model_assessments(
    hw: &HardwareSnapshot,
    catalog_dir: Option<&Path>,
    live_models: &[LiveModelInfo],
) -> Vec<ModelAssessment> {
    let entries = selected_catalog_entries(catalog_dir);
    assess_catalog_entries(hw, &entries, live_models, false)
}

pub(crate) fn collect_generation_assessments(
    hw: &HardwareSnapshot,
    catalog_dir: Option<&Path>,
    live_models: &[LiveModelInfo],
) -> Vec<ModelAssessment> {
    let entries = selected_catalog_entries(catalog_dir);
    assess_catalog_entries(hw, &entries, live_models, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hw(allocatable_gib: f64, bw_gbs: f64) -> HardwareSnapshot {
        HardwareSnapshot {
            total_ram_gib: allocatable_gib + 4.0,
            allocatable_gib,
            reserve_gib: 4.0,
            peak_bandwidth_gbs: bw_gbs,
            ..HardwareSnapshot::default()
        }
    }

    #[test]
    fn assess_model_classifies_uma_ssd_and_no_fit() {
        let hw = sample_hw(24.0, 200.0);

        let small = assess_model(
            &hw,
            "qwen3-0.6b",
            "generation",
            Some(0.6),
            Some(4096),
            "Qwen/Qwen3-0.6B-GGUF",
            true,
            false,
            false,
            None,
        );
        assert_eq!(small.verdict, FitVerdict::FitsInUma);
        assert!(small.est_decode_tok_s.is_some());

        let medium = assess_model(
            &hw,
            "big-moe",
            "generation",
            Some(36.0),
            Some(8192),
            "test/big",
            false,
            false,
            false,
            None,
        );
        assert!(matches!(medium.verdict, FitVerdict::StreamsFromSsd { .. }));
        assert!(medium.est_decode_tok_s.is_some());

        let huge = assess_model(
            &hw,
            "giant",
            "generation",
            Some(120.0),
            Some(32768),
            "test/giant",
            false,
            false,
            false,
            None,
        );
        assert!(matches!(huge.verdict, FitVerdict::DoesNotFit { .. }));
        assert!(huge.est_decode_tok_s.is_none());
    }

    #[test]
    fn assess_catalog_entries_filters_generation_only_and_keeps_live_models() {
        let hw = sample_hw(48.0, 200.0);
        let entries = vec![
            CatalogModelEntry {
                id: "qwen4-35b-a3b".to_owned(),
                kind: "generation".to_owned(),
                context: Some(32768),
                approx_gib: Some(24.0),
                source: "hf:test".to_owned(),
                files: vec![],
            },
            CatalogModelEntry {
                id: "muse-glimmer".to_owned(),
                kind: "generation".to_owned(),
                context: Some(32768),
                approx_gib: Some(12.0),
                source: "hf:test".to_owned(),
                files: vec![],
            },
            CatalogModelEntry {
                id: "qwen3-embedding-0.6b".to_owned(),
                kind: "embedding".to_owned(),
                context: Some(4096),
                approx_gib: Some(0.6),
                source: "hf:test".to_owned(),
                files: vec![],
            },
        ];
        let live = vec![LiveModelInfo {
            id: "server-only".to_owned(),
            state: "loaded".to_owned(),
            context_length: 4096,
            kv_used_blocks: None,
            kv_max_blocks: None,
            failed: false,
        }];
        let out = assess_catalog_entries(&hw, &entries, &live, true);
        let ids: Vec<&str> = out.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"qwen4-35b-a3b"));
        assert!(ids.contains(&"muse-glimmer"));
        assert!(ids.contains(&"server-only"));
        assert!(!ids.contains(&"qwen3-embedding-0.6b"));
    }
}
