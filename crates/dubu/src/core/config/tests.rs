use std::collections::HashMap;
use std::fs;

use super::*;
use crate::core::npu::{NpuBackendKind, NpuCapability, NpuMode, NpuVendor, NpuZeroCopyKind};
use crate::core::profile::DeviceProfile;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn mock_npu(vendor: NpuVendor, tops: f64, raw_gemm: bool) -> NpuCapability {
    NpuCapability {
        available: true,
        vendor,
        backend: NpuBackendKind::Reference,
        device_name: "mock".into(),
        arch_id: "mock".into(),
        estimated_tops: tops,
        supported_dtypes: Vec::new(),
        supports_raw_gemm: raw_gemm,
        supports_stateful_kv: true,
        zero_copy: NpuZeroCopyKind::None,
        runtime_path: None,
        unavailable_reason: None,
        fingerprint: "mock-fp".into(),
    }
}

#[test]
fn dubu_config_scales_across_uma_tiers_and_vendors() {
    let m4 = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
    let ane = mock_npu(NpuVendor::AppleAne, 38.0, false);
    let compact = DubuConfig::for_hardware(&m4, &ane, 24 * GIB, 10);
    assert_eq!(compact.engine.max_batch, 32);
    assert_eq!(compact.engine.ctx, 4096);
    assert_eq!(compact.server.max_concurrent_requests, 2);
    assert_eq!(compact.server.max_loaded_models, 1);

    let x2e = DeviceProfile::for_adreno("Qualcomm Adreno X2-90", "wgpu", 64, 32768, true);
    let hex = mock_npu(NpuVendor::QualcommHexagon, 80.0, false);
    let mid = DubuConfig::for_hardware(&x2e, &hex, 48 * GIB, 18);
    assert_eq!(mid.engine.max_batch, 64);
    assert_eq!(mid.engine.ctx, 8192);
    assert_eq!(mid.npu.draft_tokens, 5);

    let halo = DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "hip", 64, 65536, true);
    let xdna2 = mock_npu(NpuVendor::AmdXdna, 50.0, true);
    let large = DubuConfig::for_hardware(&halo, &xdna2, 128 * GIB, 16);
    assert_eq!(large.engine.max_batch, 1536);
    assert_eq!(large.engine.ctx, 16384);
    assert_eq!(large.server.max_concurrent_requests, 8);
    assert_eq!(large.server.max_loaded_models, 4);
}

#[test]
fn sparse_toml_merge_preserves_hardware_defaults() {
    let halo = DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "hip", 64, 65536, true);
    let xdna2 = mock_npu(NpuVendor::AmdXdna, 50.0, true);
    let mut cfg = DubuConfig::for_hardware(&halo, &xdna2, 128 * GIB, 16);
    let mut prov = ConfigProvenance::default();

    let patch: PartialDubuConfig = toml::from_str(
        r#"
[server]
port = 9000

[models.qwen4-35b-a3b]
ctx = 32768
role = "live"
"#,
    )
    .unwrap();
    cfg.merge_partial(patch, Some(&mut prov));
    // Overridden fields update and record provenance.
    assert_eq!(cfg.server.port, 9000);
    assert_eq!(prov.get("server.port"), ConfigSource::File);
    // Untouched hardware-tuned fields remain intact.
    assert_eq!(cfg.engine.ctx, 16384);
    assert_eq!(cfg.engine.max_batch, 1536);
    assert_eq!(prov.get("engine.ctx"), ConfigSource::Hardware);
    assert_eq!(cfg.models["qwen4-35b-a3b"].ctx, Some(32768));
}

#[test]
fn env_and_set_overlay_and_validation() {
    let mut cfg = DubuConfig::default();
    let mut prov = ConfigProvenance::default();
    let env = HashMap::from([
        ("DUBU_NPU__MODE", "hybrid"),
        ("DUBU_NPU__PREFERRED_VENDOR", "intel"),
        ("DUBU_NPU__DRAFT_TOKENS", "6"),
        ("DUBU_NPU__MAX_CACHE_MB", "4096"),
        ("DUBU_ENGINE__MAX_BATCH", "256"),
        ("DUBU_ENGINE__CTX", "8192"),
        ("DUBU_SERVER__MAX_CONCURRENT_REQUESTS", "6"),
        ("DUBU_SERVER__MAX_LOADED_MODELS", "3"),
    ]);
    cfg.apply_env_with(|k| env.get(k).map(|s| (*s).to_owned()), Some(&mut prov))
        .unwrap();
    assert_eq!(cfg.npu.mode, NpuMode::Hybrid);
    assert_eq!(cfg.npu.preferred_vendor, Some(NpuVendor::IntelNpu));
    assert_eq!(cfg.npu.draft_tokens, 6);
    assert_eq!(cfg.npu.max_cache_bytes, 4096 * MIB);
    assert_eq!(cfg.engine.max_batch, 256);
    assert_eq!(cfg.engine.ctx, 8192);
    assert_eq!(prov.get("engine.ctx"), ConfigSource::Env);

    cfg.apply_set("engine.speculative.strategy=self_draft", Some(&mut prov))
        .unwrap();
    cfg.apply_set("cluster.layer_split=14,14", Some(&mut prov))
        .unwrap();
    assert_eq!(
        cfg.engine.speculative.strategy,
        DraftStrategyKind::SelfDraft
    );
    assert_eq!(cfg.cluster.layer_split, Some(vec![14, 14]));
    assert_eq!(prov.get("cluster.layer_split"), ConfigSource::Cli);

    let path = std::env::temp_dir().join("dubu_core_dubu_toml_test.toml");
    fs::write(&path, cfg.to_commented_toml()).unwrap();
    let patch = DubuConfig::load_toml_patch(&path).unwrap();
    let _ = fs::remove_file(&path);
    assert!(patch.server.is_some());

    cfg.server.max_concurrent_requests = 0;
    assert!(cfg.validate().is_err());
}

#[test]
fn memory_tiers_toml_env_and_validation() {
    use crate::core::memory::{MemoryTierPolicy, SpillAccessPath, SpillTierKind};

    let mut cfg = DubuConfig::default();
    let mut prov = ConfigProvenance::default();
    let patch: PartialDubuConfig = toml::from_str(
        r#"
[memory]
auto_detect = false
policy = "fast-zone-first"
gpu_heap_cap_gb = 24.0

[[memory.tiers]]
id = "nvme-spill"
kind = "nvme-ssd"
access = "direct-block-io"
capacity_gib = 16.0
daily_tbw_budget_gb = 300.0
"#,
    )
    .unwrap();
    cfg.merge_partial(patch, Some(&mut prov));
    cfg.validate().unwrap();
    assert!(!cfg.memory.auto_detect);
    assert_eq!(cfg.memory.policy, MemoryTierPolicy::FastZoneFirst);
    assert_eq!(prov.get("memory.policy"), ConfigSource::File);
    assert_eq!(cfg.memory.tiers.len(), 1);
    assert_eq!(cfg.memory.tiers[0].kind, SpillTierKind::NvmeSsd);
    assert_eq!(
        cfg.memory.tiers[0].effective_access(),
        SpillAccessPath::DirectBlockIo
    );
    assert_eq!(
        cfg.memory.tiers[0].effective_tbw_budget_bytes(),
        Some(300_000_000_000)
    );

    let env = HashMap::from([
        ("DUBU_MEMORY__POLICY", "volatile-only"),
        ("DUBU_MEMORY__CHANNELS", "8G+48G@5600"),
    ]);
    cfg.apply_env_with(|k| env.get(k).map(|s| (*s).to_owned()), Some(&mut prov))
        .unwrap();
    assert_eq!(cfg.memory.policy, MemoryTierPolicy::VolatileOnly);
    assert_eq!(cfg.memory.channels.as_deref(), Some("8G+48G@5600"));
    assert_eq!(prov.get("memory.policy"), ConfigSource::Env);
}
