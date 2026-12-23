use std::path::Path;

#[cfg(test)]
pub(crate) use dubu_catalog::fit::assess_model;
pub(crate) use dubu_catalog::fit::{
    FitVerdict, HardwareSnapshot, LiveModelRef, ModelAssessment, TierSnapshot, assess_catalog,
    infer_size_tier,
};
use dubu_catalog::{
    CatalogModelEntry, DEFAULT_HF_ENDPOINT, DEFAULT_HF_REPO, DEFAULT_HF_REVISION, HubConfig, Paths,
    load_selected_catalog_local, resolve_selected_hub,
};
use dubu_core::{DubuConfig, MemoryBudget, MemoryTopology, apply_memory_config_to_graph};
use dubu_kernels::{BackendPreference, Device};

use crate::server_client::LiveModelInfo;

const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

pub(crate) fn probe_hardware_snapshot_with_device(dev: Option<&Device>) -> HardwareSnapshot {
    let topo = MemoryTopology::detect();
    let budget = MemoryBudget::for_topology(&topo);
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
    let mut stack = DubuConfig::default();
    let paths = Paths::resolve();
    if paths.config_path.is_file()
        && let Ok(patch) = DubuConfig::load_toml_patch(&paths.config_path)
    {
        stack.merge_partial(patch, None);
    }
    let mut graph = dev
        .map(Device::resource_graph)
        .unwrap_or_else(dubu_topo::discover_host_graph);
    let _ = apply_memory_config_to_graph(&mut graph, &stack.memory, &stack.ssd);
    let memory_tiers: Vec<TierSnapshot> = graph
        .backing_groups
        .iter()
        .map(|bg| {
            let bw_gbs = graph
                .links
                .iter()
                .filter(|l| {
                    graph
                        .alloc_domain(l.src)
                        .is_some_and(|d| d.backing == bg.id)
                        || graph
                            .alloc_domain(l.dst)
                            .is_some_and(|d| d.backing == bg.id)
                })
                .map(|l| l.eff_bw_bytes_per_sec / 1.0e9)
                .fold(0.0f64, f64::max);
            let verified = bg.kind.is_volatile()
                || graph.links.iter().any(|l| {
                    l.verified
                        && graph
                            .alloc_domain(l.src)
                            .is_some_and(|d| d.backing == bg.id)
                });
            TierSnapshot {
                id: bg.name.clone(),
                kind: format!("{:?}", bg.kind).to_ascii_lowercase(),
                access: if bg.kind.is_volatile() {
                    "uma-or-device".to_owned()
                } else if verified {
                    "direct-io".to_owned()
                } else {
                    "unimplemented".to_owned()
                },
                usable_gib: Some(bg.usable_bytes() as f64 / GIB_F),
                bandwidth_gbs: if bw_gbs > 0.0 {
                    bw_gbs
                } else {
                    peak_bandwidth_gbs
                },
                is_volatile: bg.kind.is_volatile(),
                enabled: verified,
            }
        })
        .collect();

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
        memory_tiers,
    }
}

pub(crate) fn probe_hardware_snapshot(backend_arg: &str) -> HardwareSnapshot {
    let dev = BackendPreference::parse(backend_arg)
        .and_then(Device::init)
        .ok();
    probe_hardware_snapshot_with_device(dev.as_ref())
}

pub(crate) fn assess_catalog_entries(
    hw: &HardwareSnapshot,
    catalog_entries: &[CatalogModelEntry],
    live_models: &[LiveModelInfo],
    generation_only_catalog: bool,
) -> Vec<ModelAssessment> {
    let refs: Vec<LiveModelRef> = live_models
        .iter()
        .map(|m| LiveModelRef {
            id: m.id.clone(),
            state: m.state.clone(),
            context_length: m.context_length,
        })
        .collect();
    assess_catalog(hw, catalog_entries, &refs, generation_only_catalog)
}

fn selected_catalog_entries(catalog_dir: Option<&Path>) -> Vec<CatalogModelEntry> {
    let paths = Paths::resolve();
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
        assert!(ids.contains(&"server-only"));
        assert!(!ids.contains(&"qwen3-embedding-0.6b"));
    }
}
