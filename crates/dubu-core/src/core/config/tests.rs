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
    // Apple metal-native 24 GiB default is the small-model ceiling; load resolves 128 vs 32 per model.
    assert_eq!(compact.engine.max_batch, 128);
    assert_eq!(compact.engine.ctx, 4096);
    assert_eq!(compact.server.max_concurrent_requests, 8);
    assert_eq!(compact.server.max_loaded_models, 1);

    let x2e = DeviceProfile::for_adreno("Qualcomm Adreno X2-90", "wgpu", 64, 32768, true);
    let hex = mock_npu(NpuVendor::QualcommHexagon, 80.0, false);
    let mid = DubuConfig::for_hardware(&x2e, &hex, 48 * GIB, 18);
    assert_eq!(mid.engine.max_batch, 64);
    assert_eq!(mid.engine.ctx, 8192);
    assert_eq!(mid.server.max_concurrent_requests, 16);
    assert_eq!(mid.npu.draft_tokens, 5);

    let halo = DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "hip", 64, 65536, true);
    let xdna2 = mock_npu(NpuVendor::AmdXdna, 50.0, true);
    let large = DubuConfig::for_hardware(&halo, &xdna2, 128 * GIB, 16);
    assert_eq!(large.engine.max_batch, 512);
    assert_eq!(large.engine.ctx, 16384);
    assert_eq!(large.server.max_concurrent_requests, 64);
    assert_eq!(large.server.max_loaded_models, 4);
}

#[test]
fn server_concurrency_scales_across_all_ram_tiers_without_shrinking_prefill_batch() {
    assert_eq!(ServerStackConfig::default().max_concurrent_requests, 16);

    let halo = DeviceProfile::for_strix_halo("AMD Radeon 8060S (gfx1151)", "hip", 64, 65536, true);
    let xdna2 = mock_npu(NpuVendor::AmdXdna, 50.0, true);

    let t24 = DubuConfig::for_hardware(&halo, &xdna2, 24 * GIB, 16);
    let t48 = DubuConfig::for_hardware(&halo, &xdna2, 48 * GIB, 16);
    let t80 = DubuConfig::for_hardware(&halo, &xdna2, 80 * GIB, 16);
    let t128 = DubuConfig::for_hardware(&halo, &xdna2, 128 * GIB, 16);
    let t192 = DubuConfig::for_hardware(&halo, &xdna2, 192 * GIB, 16);

    assert_eq!(t24.server.max_concurrent_requests, 8);
    assert_eq!(t48.server.max_concurrent_requests, 16);
    assert_eq!(t80.server.max_concurrent_requests, 32);
    assert_eq!(t128.server.max_concurrent_requests, 64);
    assert_eq!(t192.server.max_concurrent_requests, 64);

    // High-throughput GPUs keep full prefill scratch token capacity decoupled from HTTP concurrency.
    assert!(t48.engine.max_batch >= 512);
    assert!(t80.engine.max_batch >= 512);
    assert_eq!(t128.engine.max_batch, 512);
    assert!(t192.engine.max_batch >= 512);
}

#[test]
fn apple_metal_native_default_requires_small_model_tier() {
    let ane = mock_npu(NpuVendor::AppleAne, 38.0, false);
    let m4_metal = DeviceProfile::for_apple_silicon("Apple M4", "metal-native", 32, 32768, true);
    let compact = DubuConfig::for_hardware(&m4_metal, &ane, 24 * GIB, 10);
    assert_eq!(
        compact.engine.max_batch,
        crate::core::profile::APPLE_SMALL_MODEL_PREFILL_BATCH
    );

    // Non-metal-native Apple backends keep the conservative 32-token default.
    let m4_wgpu = DeviceProfile::for_apple_silicon("Apple M4", "wgpu", 32, 32768, true);
    let wgpu_cfg = DubuConfig::for_hardware(&m4_wgpu, &ane, 24 * GIB, 10);
    assert_eq!(wgpu_cfg.engine.max_batch, 32);

    // M5+ (48 GiB) keeps its existing 128 platform bound.
    let m5 = DeviceProfile::for_apple_silicon("Apple M5 Pro", "metal-native", 32, 32768, true);
    let m5_cfg = DubuConfig::for_hardware(&m5, &ane, 48 * GIB, 12);
    assert_eq!(m5_cfg.engine.max_batch, 128);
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
    assert_eq!(cfg.engine.max_batch, 512);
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
        ("DUBU_ENGINE__SPECULATIVE__SUFFIX_BATCHER", "true"),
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
    assert!(cfg.engine.speculative.suffix_batcher);
    assert_eq!(prov.get("engine.ctx"), ConfigSource::Env);
    assert_eq!(
        prov.get("engine.speculative.suffix_batcher"),
        ConfigSource::Env
    );

    cfg.apply_set("engine.speculative.strategy=self_draft", Some(&mut prov))
        .unwrap();
    cfg.apply_set("cluster.layer_split=14,14", Some(&mut prov))
        .unwrap();
    cfg.apply_set("ssd.offload=always", Some(&mut prov))
        .unwrap();
    cfg.apply_set("ssd.cache_mb=512", Some(&mut prov)).unwrap();
    cfg.apply_set("server.reasoning=true", Some(&mut prov))
        .unwrap();
    assert_eq!(
        cfg.engine.speculative.strategy,
        DraftStrategyKind::SelfDraft
    );
    assert_eq!(cfg.cluster.layer_split, Some(vec![14, 14]));
    assert_eq!(prov.get("cluster.layer_split"), ConfigSource::Cli);
    assert_eq!(cfg.ssd.dram_cache_bytes, 512 * MIB);
    assert!(cfg.server.reasoning);

    let path = std::env::temp_dir().join("dubu_core_dubu_toml_test.toml");
    fs::write(&path, cfg.to_commented_toml()).unwrap();
    let patch = DubuConfig::load_toml_patch(&path).unwrap();
    let _ = fs::remove_file(&path);
    assert!(patch.server.is_some());
    assert_eq!(patch.ssd.and_then(|s| s.cache_mb), Some(512));
    assert_eq!(patch.npu.and_then(|n| n.max_cache_mb), Some(4096));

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

#[test]
fn all_config_keys_roundtrip_via_set_and_toml_patch() {
    let samples: &[(&str, &str)] = &[
        ("hub.endpoint", "https://huggingface.co"),
        ("hub.repo", "dubu-stack/catalog"),
        ("hub.revision", "main"),
        ("runtime.backend", "auto"),
        ("runtime.default_model", "qwen3-0.6b"),
        ("runtime.live_model", "qwen4-35b-a3b"),
        ("runtime.auto_deps", "false"),
        ("engine.ctx", "8192"),
        ("engine.max_batch", "64"),
        ("engine.kv_dtype", "q8"),
        ("engine.repack_soa", "true"),
        ("engine.recipe", "strix-halo-gemma4"),
        ("engine.reserve_ram_fraction", "0.15"),
        ("engine.speculative.strategy", "ngram"),
        ("engine.speculative.k", "4"),
        ("engine.speculative.expert_budget", "8"),
        ("engine.speculative.adaptive_k", "true"),
        ("engine.speculative.suffix_batcher", "true"),
        ("memory.auto_detect", "true"),
        ("memory.policy", "fast-zone-first"),
        ("memory.channels", "8G+48G@5600"),
        ("memory.gpu_heap_cap_gb", "24.0"),
        ("memory.topology_file", "/tmp/topo.toml"),
        ("ssd.offload", "always"),
        ("ssd.cache_mb", "512"),
        ("ssd.io_threads", "4"),
        ("ssd.direct_io", "true"),
        ("ssd.kv_spill_dir", "/tmp/kv"),
        ("ssd.kv_spill_max_mb", "1024"),
        ("npu.mode", "hybrid"),
        ("npu.preferred_vendor", "amd"),
        ("npu.draft_model", "/tmp/draft.gguf"),
        ("npu.draft_url", "http://127.0.0.1:52625"),
        ("npu.draft_tokens", "4"),
        ("npu.async_draft", "true"),
        ("npu.parallel_split", "true"),
        ("npu.prefill_min_batch", "64"),
        ("npu.min_speedup_ratio", "1.2"),
        ("npu.max_consecutive_fallbacks", "3"),
        ("npu.max_concurrent_jobs", "2"),
        ("npu.max_cache_mb", "2048"),
        ("npu.max_ram_mb", "1024"),
        ("npu.wddm_overflow_layers", "2"),
        ("npu.cache_dir", "/tmp/npu"),
        ("npu.wait_compile", "false"),
        ("npu.power_profile", "max-efficiency"),
        ("npu.power_budget_watts", "45.0"),
        ("npu.prewarm_budget_ms", "150"),
        ("server.host", "127.0.0.1"),
        ("server.port", "13828"),
        ("server.max_concurrent_requests", "4"),
        ("server.max_loaded_models", "2"),
        ("server.request_timeout_secs", "300"),
        ("server.default_max_tokens", "256"),
        ("server.max_body_bytes", "16777216"),
        ("server.api_key_file", "/tmp/api.key"),
        ("server.admin_key_file", "/tmp/admin.key"),
        ("server.tls_cert", "/tmp/tls.crt"),
        ("server.tls_key", "/tmp/tls.key"),
        ("server.reasoning", "true"),
        ("server.cors_origins", "http://localhost:3000"),
        ("admission.enabled", "true"),
        ("admission.os_reserve_gib", "16"),
        ("admission.max_junction_c", "95.0"),
        ("admission.coordination_file", "/tmp/coord.json"),
        ("media.enabled", "true"),
        ("media.backend", "native"),
        ("media.extra_comfy_urls", "http://127.0.0.1:8189"),
        ("media.max_active_jobs", "16"),
        ("media.comfy_url", "http://127.0.0.1:8188"),
        ("media.state_dir", "/tmp/media"),
        ("media.model_root", "/tmp/media-models"),
        ("media.lock_path", "catalog/media/models.json"),
        ("media.workflows_dir", "catalog/media/workflows"),
        ("media.tts_url", "http://127.0.0.1:9001"),
        ("media.stt_url", "http://127.0.0.1:9002"),
        ("media.disabled_models", "legacy"),
        ("media.render_device", "/dev/dri/renderD128"),
        ("media.upstream_url", "http://127.0.0.1:9003"),
        ("media.upstream_key_file", "/tmp/media.key"),
        ("cluster.mode", "tp"),
        ("cluster.world_size", "2"),
        ("cluster.rank", "0"),
        ("cluster.transport", "usb4-ip"),
        ("cluster.bootstrap", "127.0.0.1:42100"),
        ("cluster.wire_dtype", "bf16"),
        ("cluster.usb4_socket", "/tmp/usb4.sock"),
        ("cluster.usb4_addr", "10.0.0.1"),
        ("cluster.layer_split", "14,14"),
        ("cluster.hetero_policy", "balanced"),
        ("cluster.profile", "28gb"),
    ];
    let known: std::collections::BTreeSet<&str> =
        DubuConfig::schema_keys().iter().map(|k| k.key).collect();
    let covered: std::collections::BTreeSet<&str> = samples.iter().map(|(k, _)| *k).collect();
    assert_eq!(
        covered, known,
        "samples must cover every CONFIG_KEYS entry exactly"
    );

    let mut cfg = DubuConfig::default();
    let mut doc = toml::Table::new();
    for &(key, raw_val) in samples {
        cfg.apply_set(&format!("{key}={raw_val}"), None).unwrap();
        let val = match key {
            "server.cors_origins" => toml::Value::try_from(&cfg.server.cors_origins).unwrap(),
            "media.extra_comfy_urls" => toml::Value::try_from(&cfg.media.extra_comfy_urls).unwrap(),
            "media.disabled_models" => toml::Value::try_from(&cfg.media.disabled_models).unwrap(),
            "cluster.layer_split" => {
                toml::Value::try_from(cfg.cluster.layer_split.as_ref().unwrap()).unwrap()
            }
            _ => {
                if raw_val == "true" {
                    toml::Value::Boolean(true)
                } else if raw_val == "false" {
                    toml::Value::Boolean(false)
                } else if let Ok(i) = raw_val.parse::<i64>() {
                    toml::Value::Integer(i)
                } else if let Ok(f) = raw_val.parse::<f64>() {
                    toml::Value::Float(f)
                } else {
                    toml::Value::String(raw_val.to_owned())
                }
            }
        };
        let mut cursor = &mut doc;
        let parts: Vec<&str> = key.split('.').collect();
        for &part in &parts[..parts.len() - 1] {
            cursor = cursor
                .entry(part.to_owned())
                .or_insert_with(|| toml::Value::Table(toml::Table::new()))
                .as_table_mut()
                .unwrap();
        }
        cursor.insert(parts[parts.len() - 1].to_owned(), val);
    }
    cfg.validate().unwrap();
    let rendered = toml::to_string_pretty(&doc).unwrap();
    let patch: PartialDubuConfig = toml::from_str(&rendered).unwrap();
    let mut merged = DubuConfig::default();
    merged.merge_partial(patch, None);
    merged.validate().unwrap();
    assert_eq!(merged, cfg);
}

#[test]
fn speculative_suffix_batcher_config_plumbing_defaults_off() {
    let default = DubuConfig::default();
    assert!(!default.engine.speculative.suffix_batcher);
    assert!(!default.engine.speculative.suffix_batcher());
    assert!(!default.engine.speculative.is_suffix());
    assert!(!default.engine.speculative.is_active());

    let mut cfg = DubuConfig::default();
    let mut prov = ConfigProvenance::default();
    cfg.apply_set("engine.speculative.strategy=suffix", Some(&mut prov))
        .unwrap();
    assert!(cfg.engine.speculative.is_active());
    assert!(cfg.engine.speculative.is_suffix());
    assert!(!cfg.engine.speculative.is_ngram());
    assert!(!cfg.engine.speculative.suffix_batcher);
    cfg.apply_set("engine.speculative.suffix_batcher=true", Some(&mut prov))
        .unwrap();
    assert!(cfg.engine.speculative.suffix_batcher());
    assert_eq!(
        prov.get("engine.speculative.suffix_batcher"),
        ConfigSource::Cli
    );

    let toml_patch: PartialDubuConfig = toml::from_str(
        "[engine.speculative]\nstrategy = \"suffix\"\nk = 3\nsuffix_batcher = true\n",
    )
    .unwrap();
    let mut merged = DubuConfig::default();
    merged.merge_partial(toml_patch, None);
    assert!(merged.engine.speculative.suffix_batcher());
    assert_eq!(merged.engine.speculative.k, 3);
    assert!(merged.engine.speculative.is_suffix());
    let dumped = merged.to_commented_toml();
    assert!(
        dumped.contains("suffix_batcher = true"),
        "commented dump missing suffix_batcher:\n{dumped}"
    );
    assert!(
        dumped.contains("strategy = \"suffix\""),
        "commented dump missing suffix strategy:\n{dumped}"
    );
    let path = std::env::temp_dir().join("dubu_suffix_batcher_dump.toml");
    fs::write(&path, dumped).unwrap();
    let roundtrip = DubuConfig::load_toml_patch(&path).unwrap();
    let _ = fs::remove_file(&path);
    let sp = roundtrip
        .engine
        .expect("engine patch")
        .speculative
        .expect("speculative patch");
    assert_eq!(sp.suffix_batcher, Some(true));
    assert_eq!(sp.strategy, Some(DraftStrategyKind::Suffix));

    let key = CONFIG_KEYS
        .iter()
        .find(|k| k.key == "engine.speculative.suffix_batcher")
        .expect("suffix_batcher schema key");
    assert_eq!(key.env, "DUBU_ENGINE__SPECULATIVE__SUFFIX_BATCHER");
    assert_eq!(key.kind, "bool");
    assert_eq!(
        DraftStrategyKind::parse("suffix").unwrap(),
        DraftStrategyKind::Suffix
    );
    assert_eq!(
        DraftStrategyKind::parse("suffix-only").unwrap(),
        DraftStrategyKind::Suffix
    );
    assert_eq!(DraftStrategyKind::Suffix.as_str(), "suffix");
    assert!(DraftStrategyKind::parse("bogus").is_err());
}

#[test]
fn custom_recipes_toml_validation_and_commented_dump() {
    let mut cfg = DubuConfig::default();
    let patch: PartialDubuConfig = toml::from_str(
        r#"
[engine]
recipe = "my-spark-long"

[recipes.my-spark-long]
extends = "nvidia-dgx-spark"
kv_dtype_hint = "q4"
max_batch_override = 256
sync_every_n_layers = 8
"#,
    )
    .unwrap();
    cfg.merge_partial(patch, None);
    cfg.validate().unwrap();
    assert_eq!(cfg.engine.recipe, "my-spark-long");
    assert_eq!(
        cfg.recipes["my-spark-long"].extends.as_deref(),
        Some("nvidia-dgx-spark")
    );
    let dumped = cfg.to_commented_toml();
    assert!(
        dumped.contains("recipe = \"my-spark-long\""),
        "commented dump missing engine.recipe:\n{dumped}"
    );

    let mut bad = DubuConfig::default();
    bad.engine.recipe = "unknown-recipe-name".to_owned();
    assert!(bad.validate().is_err());
}

#[test]
fn runtime_auto_deps_defaults_true_and_respects_toml_and_env() {
    let mut cfg = DubuConfig::default();
    assert!(cfg.runtime.auto_deps);
    assert!(!cfg.to_commented_toml().contains("auto_deps = false"));

    let patch: PartialDubuConfig = toml::from_str("[runtime]\nauto_deps = false\n").unwrap();
    cfg.merge_partial(patch, None);
    assert!(!cfg.runtime.auto_deps);
    assert!(cfg.to_commented_toml().contains("auto_deps = false"));

    let mut env_cfg = DubuConfig::default();
    env_cfg
        .apply_env_with(
            |key| (key == "DUBU_RUNTIME__AUTO_DEPS").then(|| "false".to_owned()),
            None,
        )
        .unwrap();
    assert!(!env_cfg.runtime.auto_deps);
}
