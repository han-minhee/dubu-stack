use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::catalog::hub::{
    CatalogModelEntry, DEFAULT_HF_REPO, ModelRegistry, Paths, built_in_starter_entry,
};
use crate::catalog::setup::recommend_model;

const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierSnapshot {
    pub id: String,
    pub kind: String,
    pub access: String,
    pub usable_gib: Option<f64>,
    pub bandwidth_gbs: f64,
    pub is_volatile: bool,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSnapshot {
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
    #[serde(default)]
    pub memory_tiers: Vec<TierSnapshot>,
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
            memory_tiers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveModelRef {
    pub id: String,
    pub state: String,
    pub context_length: usize,
}

pub fn infer_size_tier(allocatable_gib: f64) -> String {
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
pub enum FitVerdict {
    FitsInUma,
    StreamsFromSsd { uma_gib: f64, ssd_gib: f64 },
    DoesNotFit { deficit_gib: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAssessment {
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
pub fn assess_model(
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

pub fn assess_catalog(
    hw: &HardwareSnapshot,
    catalog_entries: &[CatalogModelEntry],
    live_models: &[LiveModelRef],
    generation_only_catalog: bool,
) -> Vec<ModelAssessment> {
    let paths = Paths::resolve();
    let registry = match ModelRegistry::load(&paths.registry_path) {
        Ok(reg) => reg,
        Err(err) => {
            tracing::warn!(
                error = %err,
                path = %paths.registry_path.display(),
                "failed to load model registry; ignoring installed models"
            );
            ModelRegistry::default()
        }
    };
    assess_catalog_with_registry(
        hw,
        catalog_entries,
        live_models,
        &registry,
        generation_only_catalog,
    )
}

pub fn assess_catalog_with_registry(
    hw: &HardwareSnapshot,
    catalog_entries: &[CatalogModelEntry],
    live_models: &[LiveModelRef],
    registry: &ModelRegistry,
    generation_only_catalog: bool,
) -> Vec<ModelAssessment> {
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
            .unwrap_or_else(|| DEFAULT_HF_REPO.to_owned());
        let is_loaded = loaded_ids.get(&entry.id).copied().unwrap_or(false);
        by_id.insert(
            entry.id.clone(),
            assess_model(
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
            ),
        );
    }

    for (id, installed) in &registry.models {
        if by_id.contains_key(id) {
            continue;
        }
        let is_loaded = loaded_ids.get(id).copied().unwrap_or(false);
        by_id.insert(
            id.clone(),
            assess_model(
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
            ),
        );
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
