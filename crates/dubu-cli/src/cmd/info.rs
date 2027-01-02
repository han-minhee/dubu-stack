use std::path::Path;

use anyhow::{Context, Result, bail};
use dubu_core::core::{
    ClusterStackConfig, ConfigProvenance, ConfigSource, DubuConfig, MemoryBudget, MemoryTopology,
    NpuCapability,
};
use dubu_dist::dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::KvDType;

use crate::args::DoctorFixArg;
use crate::output;

/// Read a profile for commands that must not initialize a compute device.
pub(crate) fn profile_config(config: Option<&Path>, sets: &[String]) -> Result<DubuConfig> {
    let mut cfg = DubuConfig::default();
    let path = dubu_catalog::catalog::Paths::resolve().config_path;
    if let Some(file) = config.or_else(|| path.is_file().then_some(path.as_path())) {
        cfg.merge_partial(DubuConfig::load_toml_patch(file)?, None);
    }
    cfg.apply_env()?;
    for s in sets {
        cfg.apply_set(s, None)?;
    }
    cfg.validate()?;
    dubu_npu::npu::set_auto_deps_enabled(cfg.runtime.auto_deps);
    Ok(cfg)
}

pub(crate) fn resolve_stack_config(
    dev: &Device,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<(DubuConfig, ConfigProvenance, NpuCapability)> {
    let npu = dubu_npu::npu::probe_npu();
    let topo = MemoryTopology::detect();
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let mut stack = DubuConfig::for_hardware_with_topology(&dev.profile, &npu, &topo, cores);
    let mut prov = ConfigProvenance::default();

    let default_cfg = dubu_catalog::catalog::Paths::resolve().config_path;
    let cfg_file = config_path.or_else(|| default_cfg.is_file().then_some(default_cfg.as_path()));
    if let Some(path) = cfg_file {
        let patch = DubuConfig::load_toml_patch(path)?;
        stack.merge_partial(patch, Some(&mut prov));
    }
    stack.apply_env_with_provenance(&mut prov)?;
    for expr in sets {
        stack.apply_set(expr, Some(&mut prov))?;
    }
    if let Some(b) = backend_override {
        stack.runtime.backend = b.to_owned();
        prov.record("runtime.backend", ConfigSource::Cli);
    }
    stack.validate()?;
    dubu_npu::npu::set_auto_deps_enabled(stack.runtime.auto_deps);
    Ok((stack, prov, npu))
}

pub(crate) fn peek_backend_preference(
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> String {
    if let Some(b) = backend_override.map(str::trim).filter(|s| !s.is_empty()) {
        return b.to_owned();
    }
    let mut cfg = DubuConfig::default();
    let default_cfg = dubu_catalog::catalog::Paths::resolve().config_path;
    let cfg_file = config_path.or_else(|| default_cfg.is_file().then_some(default_cfg.as_path()));
    if let Some(path) = cfg_file
        && let Ok(patch) = DubuConfig::load_toml_patch(path)
    {
        cfg.merge_partial(patch, None);
    }
    let _ = cfg.apply_env();
    for expr in sets {
        if expr.trim_start().starts_with("runtime.backend=") {
            let _ = cfg.apply_set(expr, None);
        }
    }
    cfg.runtime.backend
}

pub(crate) fn dist_config_from_cluster(cluster: &ClusterStackConfig) -> Result<DistConfig> {
    Ok(DistConfig {
        mode: ParallelMode::parse(&cluster.mode)?,
        transport: TransportKind::parse(&cluster.transport)?,
        wire_dtype: WireDType::parse(&cluster.wire_dtype)?,
        rank: cluster.rank,
        world_size: cluster.world_size,
        bootstrap_addr: cluster.bootstrap.clone(),
        usb4_socket: cluster.usb4_socket.clone(),
        usb4_addr: cluster.usb4_addr.clone(),
        layer_split: cluster.layer_split.clone(),
        hetero_policy: HeteroPolicy::parse(&cluster.hetero_policy)?,
    })
}

pub(crate) fn resolve_kv_dtype(
    explicit: Option<&str>,
    cfg_kv_dtype: &str,
    prefer_q8_kv: bool,
) -> Result<KvDType> {
    if let Some(s) = explicit {
        return Ok(KvDType::parse(s)?);
    }
    if !cfg_kv_dtype.eq_ignore_ascii_case("auto") {
        return Ok(KvDType::parse(cfg_kv_dtype)?);
    }
    Ok(if prefer_q8_kv {
        KvDType::Q8
    } else {
        KvDType::F16
    })
}

pub(crate) fn build_config_sections(
    dev: Option<&Device>,
    stack: &DubuConfig,
    prov: &ConfigProvenance,
) -> Vec<(String, Vec<(String, String)>)> {
    let tag = |key: &str| format!("[{}]", prov.get(key).as_str());
    let mut sections = Vec::new();
    if let Some(dev) = dev {
        let ram = MemoryTopology::detect().total_reported_bytes;
        let plan = dev.compute_plan(ram);
        sections.push((
            "Platform".to_owned(),
            vec![
                ("Auto size tier".to_owned(), plan.size_profile.to_owned()),
                (
                    "Decode kernel".to_owned(),
                    format!("{:?}", plan.decode_kernel_path),
                ),
                (
                    "Prefill graph".to_owned(),
                    format!("{:?}", plan.prefill_graph_path),
                ),
                (
                    "Safe max prefill".to_owned(),
                    plan.max_safe_prefill_batch.to_string(),
                ),
                (
                    "Prefer SSD tables".to_owned(),
                    plan.prefer_ssd_offload_tables.to_string(),
                ),
            ],
        ));
    }
    sections.push((
        "Runtime & Engine".to_owned(),
        vec![
            (
                "runtime.backend".to_owned(),
                format!("{} {}", stack.runtime.backend, tag("runtime.backend")),
            ),
            (
                "runtime.default_model".to_owned(),
                format!(
                    "{} {}",
                    stack.runtime.default_model.as_deref().unwrap_or("<none>"),
                    tag("runtime.default_model")
                ),
            ),
            (
                "engine.ctx".to_owned(),
                format!(
                    "{} {}",
                    output::format_context(stack.engine.ctx),
                    tag("engine.ctx")
                ),
            ),
            (
                "engine.max_batch".to_owned(),
                format!("{} {}", stack.engine.max_batch, tag("engine.max_batch")),
            ),
            (
                "engine.kv_dtype".to_owned(),
                format!("{} {}", stack.engine.kv_dtype, tag("engine.kv_dtype")),
            ),
            (
                "engine.recipe".to_owned(),
                format!("{} {}", stack.engine.recipe, tag("engine.recipe")),
            ),
            (
                "engine.speculative".to_owned(),
                format!(
                    "{} (k={}) {}",
                    stack.engine.speculative.strategy.as_str(),
                    stack.engine.speculative.k,
                    tag("engine.speculative.strategy")
                ),
            ),
        ],
    ));
    sections.push((
        "Memory, SSD & NPU".to_owned(),
        vec![
            (
                "memory.policy".to_owned(),
                format!("{} {}", stack.memory.policy.as_str(), tag("memory.policy")),
            ),
            (
                "ssd.offload".to_owned(),
                format!(
                    "{} ({}) {}",
                    stack.ssd.mode.as_str(),
                    stack.ssd.mode.description(),
                    tag("ssd.offload")
                ),
            ),
            (
                "ssd.cache_mb".to_owned(),
                format!(
                    "{:.0} MiB {}",
                    stack.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0),
                    tag("ssd.cache_mb")
                ),
            ),
            (
                "npu.mode".to_owned(),
                format!("{} {}", stack.npu.mode.as_str(), tag("npu.mode")),
            ),
        ],
    ));
    sections.push((
        "Server & Cluster".to_owned(),
        vec![
            (
                "listen".to_owned(),
                format!(
                    "{}:{} {}",
                    stack.server.host,
                    stack.server.port,
                    tag("server.host")
                ),
            ),
            (
                "server.reasoning".to_owned(),
                format!("{} {}", stack.server.reasoning, tag("server.reasoning")),
            ),
            (
                "max_concurrent_requests".to_owned(),
                stack.server.max_concurrent_requests.to_string(),
            ),
            (
                "max_loaded_models".to_owned(),
                stack.server.max_loaded_models.to_string(),
            ),
            (
                "admission.enabled".to_owned(),
                stack.admission.enabled.to_string(),
            ),
            ("media.enabled".to_owned(), stack.media.enabled.to_string()),
            (
                "cluster".to_owned(),
                format!(
                    "mode={} world={} rank={} transport={} {}",
                    stack.cluster.mode,
                    stack.cluster.world_size,
                    stack.cluster.rank,
                    stack.cluster.transport,
                    tag("cluster.mode")
                ),
            ),
        ],
    ));
    sections
}

pub(crate) fn cmd_config_show(
    dev: Option<&Device>,
    stack: &DubuConfig,
    prov: &ConfigProvenance,
    all: bool,
    json: bool,
) -> Result<()> {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "config": stack,
                "provenance": prov.sources,
            }))?
        );
        return Ok(());
    }
    if all {
        let mut fields = Vec::new();
        let val = serde_json::to_value(stack)?;
        const MIB: u64 = 1024 * 1024;
        for doc in DubuConfig::schema_keys() {
            let rendered = match doc.key {
                "ssd.cache_mb" => (stack.ssd.dram_cache_bytes / MIB).to_string(),
                "ssd.direct_io" => stack.ssd.use_direct_io.to_string(),
                "ssd.kv_spill_max_mb" => (stack.ssd.kv_spill_max_bytes / MIB).to_string(),
                "npu.max_cache_mb" => (stack.npu.max_cache_bytes / MIB).to_string(),
                "npu.max_ram_mb" => stack
                    .npu
                    .max_npu_ram_bytes
                    .map_or_else(|| "<auto>".to_owned(), |b| (b / MIB).to_string()),
                _ => {
                    let parts: Vec<&str> = doc.key.split('.').collect();
                    let mut cur = &val;
                    for p in &parts {
                        cur = cur.get(*p).unwrap_or(&serde_json::Value::Null);
                    }
                    match cur {
                        serde_json::Value::Null => "<auto>".to_owned(),
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    }
                }
            };
            fields.push((
                doc.key,
                format!("{rendered} [{}]", prov.get(doc.key).as_str()),
            ));
        }
        print!(
            "{}",
            output::render_section("Resolved Configuration", &fields)
        );
        return Ok(());
    }
    let sections = build_config_sections(dev, stack, prov);
    for (i, (title, fields)) in sections.iter().enumerate() {
        if i > 0 {
            println!();
        }
        let borrowed: Vec<(&str, String)> = fields
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        print!("{}", output::render_section(title, &borrowed));
    }
    println!(
        "\n{}",
        output::dim(
            "Run `dubu config show --all` for every key or `dubu config keys [filter]` to browse options."
        )
    );
    Ok(())
}

pub(crate) fn cmd_config_keys(filter: Option<&str>, json: bool) -> Result<()> {
    let needle = filter.map(|s| s.trim().to_ascii_lowercase());
    let refs: Vec<&dubu_core::core::ConfigKeyDoc> = DubuConfig::schema_keys()
        .iter()
        .filter(|k| {
            needle.as_deref().is_none_or(|n| {
                n.is_empty()
                    || k.key.to_ascii_lowercase().contains(n)
                    || k.env.to_ascii_lowercase().contains(n)
                    || k.description.to_ascii_lowercase().contains(n)
            })
        })
        .collect();
    if json {
        println!("{}", serde_json::to_string_pretty(&refs)?);
        return Ok(());
    }
    if refs.is_empty() {
        println!(
            "No config keys match '{}'.",
            filter.unwrap_or_default().trim()
        );
        return Ok(());
    }
    let cols = [
        output::TableColumn::new("KEY", |k: &&dubu_core::core::ConfigKeyDoc| k.key.to_owned()),
        output::TableColumn::new("ENV", |k: &&dubu_core::core::ConfigKeyDoc| k.env.to_owned()),
        output::TableColumn::new("TYPE", |k: &&dubu_core::core::ConfigKeyDoc| {
            k.kind.to_owned()
        }),
        output::TableColumn::new("DESCRIPTION", |k: &&dubu_core::core::ConfigKeyDoc| {
            k.description.to_owned()
        }),
    ];
    print!(
        "{}",
        output::render_table(&refs, &cols, output::terminal_width())
    );
    Ok(())
}

pub(crate) fn save_config_pairs(
    config_path: Option<&Path>,
    pairs: &[String],
) -> Result<std::path::PathBuf> {
    let path = config_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dubu_catalog::catalog::Paths::resolve().config_path);

    let mut cfg = DubuConfig::default();
    let mut doc: toml::Table = if path.is_file() {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read config {}", path.display()))?;
        let patch = DubuConfig::load_toml_patch(&path)?;
        cfg.merge_partial(patch, None);
        raw.parse::<toml::Table>()
            .with_context(|| format!("parse TOML {}", path.display()))?
    } else {
        toml::Table::new()
    };

    for pair in pairs {
        cfg.apply_set(pair, None)?;
        let (raw_key, raw_val) = pair.split_once('=').context("expected section.key=value")?;
        let parts: Vec<&str> = raw_key.trim().split('.').collect();
        let val = match raw_key.trim() {
            "media.extra_comfy_urls" => toml::Value::try_from(&cfg.media.extra_comfy_urls)?,
            "media.disabled_models" => toml::Value::try_from(&cfg.media.disabled_models)?,
            "cluster.layer_split" => match &cfg.cluster.layer_split {
                Some(split) => toml::Value::try_from(split)?,
                None => {
                    if let Some(cluster) =
                        doc.get_mut("cluster").and_then(toml::Value::as_table_mut)
                    {
                        cluster.remove("layer_split");
                    }
                    continue;
                }
            },
            _ => parse_toml_scalar(raw_val.trim()),
        };
        insert_nested_toml(&mut doc, &parts, val)?;
    }
    cfg.validate()?;

    crate::onboarding::save(&path, &doc)?;
    Ok(path)
}

pub(crate) fn cmd_config_recipes(
    dev: Option<&Device>,
    stack: &DubuConfig,
    json: bool,
) -> Result<()> {
    let fallback = dubu_core::core::DeviceProfile::detect("cpu", "cpu", 1, 16384, false, false);
    let gpu = dev.map_or(&fallback, |d| &d.profile);
    let mem_topo =
        dubu_core::core::MemoryTopology::detect_with_override(stack.memory.channels.as_deref());
    let auto_resolved = dubu_core::core::ExecutionRecipe::resolve_for_host(
        "auto",
        gpu,
        mem_topo.total_reported_bytes,
        "",
        false,
        &stack.recipes,
    )
    .ok();
    let mut rows = Vec::new();
    for &name in dubu_core::core::BUILTIN_EXECUTION_RECIPES {
        if let Some(r) = dubu_core::core::ExecutionRecipe::builtin(name, gpu) {
            rows.push(r);
        }
    }
    for name in stack.recipes.keys() {
        if let Ok(r) = dubu_core::core::ExecutionRecipe::resolve_for_host(
            name,
            gpu,
            mem_topo.total_reported_bytes,
            "",
            false,
            &stack.recipes,
        ) {
            rows.push(r);
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "configured": stack.engine.recipe,
                "detected_device": gpu.name,
                "backend": gpu.backend_name,
                "auto_resolved": auto_resolved.as_ref().map(|r| &r.name),
                "recipes": rows,
            }))?
        );
        return Ok(());
    }
    println!(
        "Execution recipes (engine.recipe = {}, device = {} [{}]{})",
        stack.engine.recipe,
        gpu.name,
        gpu.backend_name,
        auto_resolved
            .as_ref()
            .map(|r| format!(", auto -> {}", r.name))
            .unwrap_or_default()
    );
    for r in &rows {
        let mut extras = Vec::new();
        if let Some(b) = r.max_batch_override {
            extras.push(format!("batch={b}"));
        }
        if let Some(s) = r.sync_every_n_layers {
            extras.push(format!("sync={s}L"));
        }
        if let Some(ref kv) = r.kv_dtype_hint {
            extras.push(format!("kv={kv}"));
        }
        let extra_str = if extras.is_empty() {
            String::new()
        } else {
            format!(" {}", extras.join(" "))
        };
        println!(
            "  {:<22} [{:<9}] rq_wmma={:<9} gemv={:<8} graph={:<3}{}  — {}",
            r.name,
            r.source.as_str(),
            r.rq_wmma.as_str(),
            r.hiprtc_gemv.as_str(),
            if r.gpu_graph { "on" } else { "off" },
            extra_str,
            r.summary
        );
    }
    Ok(())
}

fn quant_tier_label(tier: dubu_core::core::QuantFormatTier) -> &'static str {
    match tier {
        dubu_core::core::QuantFormatTier::Floating => "floating",
        dubu_core::core::QuantFormatTier::Production => "production",
        dubu_core::core::QuantFormatTier::Experimental => "experimental",
        dubu_core::core::QuantFormatTier::LegacyGguf => "legacy-gguf",
    }
}

#[derive(serde::Serialize)]
struct QuantFormatRow<'a> {
    name: &'a str,
    tier: &'static str,
    bits_per_weight: f32,
    block_size: usize,
    group_alignment: usize,
    supports_gpu_gemv: bool,
    supports_cpu_simd: bool,
    media_compatible: bool,
    format_version: u32,
}

fn render_config_formats(
    codecs: &[dubu_core::core::ext::QuantCodec],
    json: bool,
    max_width: usize,
) -> Result<String> {
    let rows: Vec<QuantFormatRow<'_>> = codecs
        .iter()
        .map(|c| QuantFormatRow {
            name: &c.name,
            tier: quant_tier_label(c.tier),
            bits_per_weight: c.bits_per_weight,
            block_size: c.block_size,
            group_alignment: c.group_alignment,
            supports_gpu_gemv: c.supports_gpu_gemv,
            supports_cpu_simd: c.supports_cpu_simd,
            media_compatible: c.media_compatible,
            format_version: c.format_version,
        })
        .collect();
    if json {
        return Ok(serde_json::to_string_pretty(&serde_json::json!({
            "formats": rows,
        }))?);
    }
    let cols = [
        output::TableColumn::new("NAME", |r: &QuantFormatRow<'_>| r.name.to_owned()),
        output::TableColumn::new("TIER", |r: &QuantFormatRow<'_>| r.tier.to_owned()),
        output::TableColumn::new("BPW", |r: &QuantFormatRow<'_>| {
            format!("{:.2}", r.bits_per_weight)
        }),
        output::TableColumn::new("BLOCK", |r: &QuantFormatRow<'_>| r.block_size.to_string()),
        output::TableColumn::new("ALIGN", |r: &QuantFormatRow<'_>| {
            r.group_alignment.to_string()
        }),
        output::TableColumn::new("GPU GEMV", |r: &QuantFormatRow<'_>| {
            if r.supports_gpu_gemv { "yes" } else { "no" }.to_owned()
        }),
        output::TableColumn::new("CPU SIMD", |r: &QuantFormatRow<'_>| {
            if r.supports_cpu_simd { "yes" } else { "no" }.to_owned()
        }),
        output::TableColumn::new("MEDIA", |r: &QuantFormatRow<'_>| {
            if r.media_compatible { "media" } else { "—" }.to_owned()
        }),
        output::TableColumn::new("VERSION", |r: &QuantFormatRow<'_>| {
            format!("v{}", r.format_version)
        }),
    ];
    let mut out = format!("Built-in quantization formats ({})\n", rows.len());
    out.push_str(&output::render_table(&rows, &cols, max_width));
    Ok(out)
}

pub(crate) fn cmd_config_formats(json: bool) -> Result<()> {
    let reg = dubu_core::core::builtin_quant_codecs();
    let rendered = render_config_formats(reg.all(), json, output::terminal_width())?;
    print!("{rendered}");
    if json {
        println!();
    }
    Ok(())
}

pub(crate) fn cmd_config_set(
    config_path: Option<&Path>,
    pairs: &[String],
    json: bool,
) -> Result<()> {
    let path = save_config_pairs(config_path, pairs)?;

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "path": path,
                "updated": pairs,
                "valid": true,
            }))?
        );
    } else {
        println!("Updated {} ({} key(s))", path.display(), pairs.len());
    }
    Ok(())
}

fn parse_toml_scalar(raw: &str) -> toml::Value {
    if raw.eq_ignore_ascii_case("true") {
        toml::Value::Boolean(true)
    } else if raw.eq_ignore_ascii_case("false") {
        toml::Value::Boolean(false)
    } else if let Ok(i) = raw.parse::<i64>() {
        toml::Value::Integer(i)
    } else if let Ok(f) = raw.parse::<f64>() {
        toml::Value::Float(f)
    } else {
        toml::Value::String(raw.to_owned())
    }
}

fn insert_nested_toml(table: &mut toml::Table, parts: &[&str], value: toml::Value) -> Result<()> {
    let Some((first, rest)) = parts.split_first() else {
        bail!("empty config key");
    };
    if rest.is_empty() {
        table.insert((*first).to_owned(), value);
        return Ok(());
    }
    let entry = table
        .entry((*first).to_owned())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let toml::Value::Table(sub) = entry else {
        bail!("config key segment '{first}' is not a table");
    };
    insert_nested_toml(sub, rest, value)
}

fn remove_nested_toml(table: &mut toml::Table, parts: &[&str]) -> bool {
    let Some((first, rest)) = parts.split_first() else {
        return false;
    };
    if rest.is_empty() {
        return table.remove(*first).is_some();
    }
    let mut removed = false;
    let mut empty_child = false;
    if let Some(toml::Value::Table(sub)) = table.get_mut(*first) {
        removed = remove_nested_toml(sub, rest);
        empty_child = sub.is_empty();
    }
    if empty_child {
        table.remove(*first);
    }
    removed
}

pub(crate) fn cmd_config_unset(
    config_path: Option<&Path>,
    keys: &[String],
    json: bool,
) -> Result<()> {
    let path = config_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dubu_catalog::catalog::Paths::resolve().config_path);
    if !path.is_file() {
        bail!("config file does not exist: {}", path.display());
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("read config {}", path.display()))?;
    let mut doc = raw
        .parse::<toml::Table>()
        .with_context(|| format!("parse TOML {}", path.display()))?;
    let mut removed = Vec::new();
    for key in keys {
        let trimmed = key.trim();
        let parts: Vec<&str> = trimmed.split('.').collect();
        if remove_nested_toml(&mut doc, &parts) {
            removed.push(trimmed.to_owned());
        }
    }
    let rendered = toml::to_string_pretty(&doc)?;
    let patch: dubu_core::core::PartialDubuConfig = toml::from_str(&rendered)
        .map_err(|e| anyhow::anyhow!("resulting config is invalid: {e}"))?;
    let mut cfg = DubuConfig::default();
    cfg.merge_partial(patch, None);
    cfg.validate()?;
    crate::onboarding::save(&path, &doc)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "path": path,
                "removed": removed,
                "valid": true,
            }))?
        );
    } else if removed.is_empty() {
        println!("No matching keys found in {}", path.display());
    } else {
        println!("Removed {} from {}", removed.join(", "), path.display());
    }
    Ok(())
}

pub(crate) fn cmd_config_validate(path: Option<&Path>, json: bool) -> Result<()> {
    let resolved = path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dubu_catalog::catalog::Paths::resolve().config_path);
    let mut cfg = DubuConfig::default();
    let patch = DubuConfig::load_toml_patch(&resolved)?;
    cfg.merge_partial(patch, None);
    cfg.validate()?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "path": resolved,
                "valid": true,
            }))?
        );
    } else {
        println!("Valid configuration: {}", resolved.display());
    }
    Ok(())
}

pub(crate) fn build_hardware_sections(
    dev: Option<&Device>,
    npu_override: Option<&NpuCapability>,
    config_path: Option<&Path>,
    sets: &[String],
    usb4_addr: Option<&str>,
    verbose: bool,
) -> Vec<(String, Vec<(String, String)>)> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = MemoryBudget::for_topology(&topo);

    let mut sections = Vec::new();
    if let Some(dev) = dev {
        let p = &dev.profile;
        let plan = dev.compute_plan(ram);
        let mut dev_fields = vec![
            ("Adapter".to_owned(), p.name.clone()),
            ("Backend".to_owned(), p.backend_name.clone()),
            ("Unified memory".to_owned(), p.unified_memory.to_string()),
            ("Auto size tier".to_owned(), plan.size_profile.to_owned()),
            (
                "Max buffer alloc".to_owned(),
                format!("{:.2} GiB", dev.max_alloc_bytes as f64 / GIB_F),
            ),
            (
                "Peak est. BW".to_owned(),
                format!("{:.1} GB/s", p.estimated_bandwidth_gbs),
            ),
        ];
        #[cfg(all(target_os = "linux", feature = "hip"))]
        if p.backend_name.contains("hip") || p.backend_name.contains("HIP") {
            let render = std::path::Path::new("/dev/dri/renderD128");
            if let Some(sclk) = dubu_core::core::host::linux::check_amdgpu_sclk(render) {
                let note = if sclk.is_low() {
                    format!(
                        "{} / {} MHz (warning: <80% max; check GPU power profile)",
                        sclk.active_mhz, sclk.max_mhz
                    )
                } else {
                    format!("{} / {} MHz", sclk.active_mhz, sclk.max_mhz)
                };
                dev_fields.push(("GPU sclk".to_owned(), note));
            }
        }
        if verbose {
            dev_fields.push(("Fingerprint".to_owned(), dev.fingerprint.clone()));
            dev_fields.push(("Target family".to_owned(), format!("{:?}", p.family)));
            dev_fields.push((
                "Decode kernel".to_owned(),
                format!("{:?}", plan.decode_kernel_path),
            ));
            dev_fields.push((
                "Prefill graph".to_owned(),
                format!("{:?}", plan.prefill_graph_path),
            ));
            dev_fields.push((
                "Safe max batch".to_owned(),
                plan.max_safe_prefill_batch.to_string(),
            ));
            dev_fields.push((
                "LLC / MALL est.".to_owned(),
                format!(
                    "{:.1} MiB",
                    p.last_level_cache_bytes as f64 / (1024.0 * 1024.0)
                ),
            ));
        }
        sections.push(("Device & Compute".to_owned(), dev_fields));
    }

    let mut mem_fields = vec![
        (
            "System RAM".to_owned(),
            format!(
                "{:.2} GiB total ({:.2} GiB allocatable, {:.2} GiB reserve)",
                ram as f64 / GIB_F,
                budget.allocatable_bytes() as f64 / GIB_F,
                budget.reserve_bytes as f64 / GIB_F
            ),
        ),
        ("Topology source".to_owned(), topo.source.clone()),
    ];
    if let Some(wddm) = dubu_core::core::WddmMemoryInfo::detect() {
        let backend_name = dev.map_or("wgpu", |d| d.profile.backend_name.as_str());
        let vk_cap = wddm.effective_gpu_heap_cap_bytes(backend_name);
        let overflow = wddm.overflow_host_ram_budget_bytes(backend_name);
        mem_fields.push((
            "WDDM free / shared".to_owned(),
            format!(
                "{:.2} GiB free / {:.2} GiB shared",
                wddm.avail_phys_bytes as f64 / GIB_F,
                wddm.dxgi_shared_system_bytes as f64 / GIB_F
            ),
        ));
        mem_fields.push((
            "Vulkan heap cap".to_owned(),
            format!(
                "{:.2} GiB (+{:.2} GiB overflow, rec {}%)",
                vk_cap as f64 / GIB_F,
                overflow as f64 / GIB_F,
                wddm.recommended_commit_limit_pct()
            ),
        ));
    }
    let mem_cfg = profile_config(config_path, sets).unwrap_or_default();
    let mut graph = dev
        .map(Device::resource_graph)
        .unwrap_or_else(dubu_core::topo::discover_host_graph);
    let _ =
        dubu_core::core::apply_memory_config_to_graph(&mut graph, &mem_cfg.memory, &mem_cfg.ssd);
    let eff_policy = mem_cfg.memory.effective_policy(&topo);
    mem_fields.push((
        "SSD offload".to_owned(),
        format!(
            "{} ({})",
            mem_cfg.ssd.mode.as_str(),
            mem_cfg.ssd.mode.description()
        ),
    ));
    mem_fields.push((
        "Memory policy".to_owned(),
        format!(
            "{} (effective: {})",
            mem_cfg.memory.policy.as_str(),
            eff_policy.as_str()
        ),
    ));
    sections.push(("Memory & Storage".to_owned(), mem_fields));

    if verbose {
        let topo_mode = if graph.is_single_backing_uma() {
            "UmaDirectPlan (single physical backing)"
        } else {
            "StagedHeteroPlan"
        };
        let topo_fields = vec![
            ("Mode".to_owned(), topo_mode.to_owned()),
            (
                "Deduplicated volatile".to_owned(),
                format!(
                    "{:.2} GiB",
                    graph.deduplicated_usable_volatile_bytes() as f64 / GIB_F
                ),
            ),
            (
                "Backing groups".to_owned(),
                graph.backing_groups.len().to_string(),
            ),
            (
                "Alloc domains".to_owned(),
                graph.alloc_domains.len().to_string(),
            ),
            (
                "Contention groups".to_owned(),
                graph.contention_groups.len().to_string(),
            ),
            (
                "Verified links".to_owned(),
                graph
                    .links
                    .iter()
                    .filter(|l| l.verified)
                    .count()
                    .to_string(),
            ),
        ];
        sections.push(("Topology Graph".to_owned(), topo_fields));
    }

    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::npu::probe_npu();
            &probed
        }
    };
    let npu_deps = dubu_npu::npu::check_npu_dependencies();
    let mut npu_fields = vec![
        (
            "Status".to_owned(),
            if npu_deps.ready && npu.available {
                "ready".to_owned()
            } else if npu.available {
                "detected (runtime incomplete)".to_owned()
            } else {
                "unavailable (GPU fallback)".to_owned()
            },
        ),
        (
            "Device".to_owned(),
            if npu.device_name.is_empty() {
                "none".to_owned()
            } else {
                npu.device_name.clone()
            },
        ),
        (
            "Est. peak TOPS".to_owned(),
            format!("{:.1}", npu.estimated_tops),
        ),
    ];
    for check in &npu_deps.checks {
        if !matches!(check.status, dubu_npu::npu::DepStatus::Ok) {
            npu_fields.push((
                format!("Check: {}", check.name),
                format!("[{}] {}", check.status.as_str(), check.detail),
            ));
        }
    }
    sections.push(("NPU".to_owned(), npu_fields));

    let usb4_ifaces = dubu_dist::dist::net::discover_usb4_interfaces_with_override(usb4_addr);
    let windows_nd2 = dubu_dist::dist::nd2::probe_nd2();
    let mut net_fields = vec![(
        "Host".to_owned(),
        format!("{} / {}", std::env::consts::OS, std::env::consts::ARCH),
    )];
    if usb4_ifaces.is_empty() {
        net_fields.push(("USB4 links".to_owned(), "none detected".to_owned()));
    } else {
        for iface in &usb4_ifaces {
            net_fields.push((
                iface.name.clone(),
                format!(
                    "{} ({}) ip={} mtu={} {:.1} Gbps",
                    iface.description,
                    iface.kind.as_str(),
                    iface.ipv4,
                    iface.mtu,
                    iface.link_speed_gbps
                ),
            ));
        }
    }
    if cfg!(target_os = "windows") || windows_nd2.available {
        net_fields.push((
            "Windows NDv2".to_owned(),
            if windows_nd2.available {
                format!(
                    "ready ({} addr(s): {:?})",
                    windows_nd2.adapter_addresses.len(),
                    windows_nd2.adapter_addresses
                )
            } else {
                format!(
                    "unavailable ({})",
                    windows_nd2
                        .reason
                        .as_deref()
                        .unwrap_or("ndprov.dll not loaded")
                )
            },
        ));
        for w in &windows_nd2.analysis.warnings {
            net_fields.push(("NDv2 warning".to_owned(), w.clone()));
        }
        if !windows_nd2.available {
            for h in &windows_nd2.hints {
                net_fields.push(("NDv2 tip".to_owned(), h.clone()));
            }
        }
    }
    sections.push(("Cluster & USB4".to_owned(), net_fields));
    sections
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_doctor(
    dev: Option<&Device>,
    npu_override: Option<&NpuCapability>,
    url_override: Option<&str>,
    config_path: Option<&Path>,
    sets: &[String],
    fix: Option<DoctorFixArg>,
    percent: Option<u32>,
    reset: bool,
    render_device: &str,
    usb4_addr: Option<&str>,
    topology_path: Option<&Path>,
    json: bool,
    verbose: bool,
) -> Result<()> {
    if let Some(fix_kind) = fix {
        return match fix_kind {
            DoctorFixArg::Wddm => run_wddm_fix(percent, reset),
            DoctorFixArg::Ttm => {
                #[cfg(target_os = "linux")]
                {
                    dubu_core::core::host::linux::check_and_optionally_write_ttm(
                        render_device,
                        !reset,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = render_device;
                    bail!("--fix ttm is only supported on Linux hosts")
                }
            }
            DoctorFixArg::Npu => {
                let rep = dubu_npu::npu::apply_npu_fixes(&dubu_npu::npu::NpuFixOptions::default())
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!("NPU runtime root: {}", rep.runtime_root.display());
                    for act in &rep.actions {
                        println!(
                            "  [{}] {}/{}: {}",
                            act.status, act.vendor, act.artifact, act.detail
                        );
                    }
                    for w in &rep.warnings {
                        println!("  [warn] {w}");
                    }
                    println!(
                        "NPU status after setup: {}",
                        if rep.ready_after {
                            "ready"
                        } else {
                            "not ready (GPU fallback remains active)"
                        }
                    );
                }
                Ok(())
            }
            DoctorFixArg::Dxc | DoctorFixArg::Rdma => {
                let kind = if fix_kind == DoctorFixArg::Dxc {
                    dubu_npu::npu::DependencyKind::Dxc
                } else {
                    dubu_npu::npu::DependencyKind::Rdma
                };
                let rep = dubu_npu::npu::install_stack_deps(&dubu_npu::npu::StackDepsOptions {
                    filter: Some(kind),
                    ..Default::default()
                })
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                print!(
                    "{}",
                    crate::cmd::deps::render_plan_report(&rep, json, output::terminal_width())?
                );
                let failed = rep.actions.iter().filter(|a| a.status == "failed").count();
                if failed > 0 {
                    bail!("{failed} dependency install action(s) failed");
                }
                Ok(())
            }
            DoctorFixArg::Auto | DoctorFixArg::Deps => {
                if fix_kind == DoctorFixArg::Auto && !json {
                    println!("Applying safe automatic host & runtime dependency fixes...");
                }
                let rep = dubu_npu::npu::apply_stack_dep_fixes(false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    match rep.memlock {
                        dubu_npu::npu::MemlockAdjustResult::Raised {
                            from_bytes,
                            to_bytes,
                        } => {
                            let to_s = if to_bytes == u64::MAX {
                                "unlimited".to_owned()
                            } else {
                                format!("{} MiB", to_bytes / (1024 * 1024))
                            };
                            println!(
                                "Host RLIMIT_MEMLOCK: raised {} MiB -> {to_s}",
                                from_bytes / (1024 * 1024)
                            );
                        }
                        dubu_npu::npu::MemlockAdjustResult::HardLimitTooLow {
                            soft_bytes,
                            hard_bytes,
                        } => {
                            println!(
                                "Host RLIMIT_MEMLOCK: soft={} MiB, hard={} MiB (< 64 MiB; set '* - memlock unlimited' in /etc/security/limits.d/99-dubu-xdna.conf)",
                                soft_bytes / (1024 * 1024),
                                hard_bytes / (1024 * 1024)
                            );
                        }
                        dubu_npu::npu::MemlockAdjustResult::AlreadySufficient { .. }
                        | dubu_npu::npu::MemlockAdjustResult::Unsupported => {}
                    }
                    println!("Runtime root: {}", rep.after.managed_runtime_root.display());
                    if rep.npu_fixes.is_empty() {
                        println!("No missing NPU runtime artifacts detected.");
                    } else {
                        for fix in &rep.npu_fixes {
                            for act in &fix.actions {
                                println!(
                                    "  [{}] {}/{}: {}",
                                    act.status, act.vendor, act.artifact, act.detail
                                );
                            }
                            for w in &fix.warnings {
                                println!("  [warn] {w}");
                            }
                        }
                    }
                    println!(
                        "NPU status after setup: {}",
                        if rep.after.npu.ready {
                            "ready"
                        } else {
                            "not ready (GPU fallback remains active)"
                        }
                    );
                }
                Ok(())
            }
        };
    }

    let server = match crate::server_client::configured_client(url_override, config_path, sets) {
        Ok((_, client)) => client.fetch_status().await,
        Err(err) => crate::server_client::LiveServerStatus::offline("", Some(err.to_string())),
    };
    let paths = dubu_catalog::catalog::Paths::resolve();
    let reg = dubu_catalog::catalog::ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    let installed_models = reg.models.len();
    let resolved_cfg_path = config_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| paths.config_path.clone());
    let mem_cfg = profile_config(config_path, sets).unwrap_or_default();
    let saved_default_model = mem_cfg.runtime.default_model.clone();
    let topo = MemoryTopology::detect();
    let budget = MemoryBudget::for_topology(&topo);
    let npu_deps = dubu_npu::npu::check_npu_dependencies();
    let stack_deps = dubu_npu::npu::check_stack_dependencies(mem_cfg.media.enabled);
    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::npu::probe_npu();
            &probed
        }
    };
    let usb4_ifaces = dubu_dist::dist::net::discover_usb4_interfaces_with_override(usb4_addr);
    let windows_nd2 = dubu_dist::dist::nd2::probe_nd2();
    let mut host_graph = dev
        .map(Device::resource_graph)
        .unwrap_or_else(dubu_core::topo::discover_host_graph);
    let _ = dubu_core::core::apply_memory_config_to_graph(
        &mut host_graph,
        &mem_cfg.memory,
        &mem_cfg.ssd,
    );
    let eff_policy = mem_cfg.memory.effective_policy(&topo);
    let validated_topology = if let Some(path) = topology_path {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read topology file {}", path.display()))?;
        let (parsed_graph, _policies) = dubu_core::topo::parse_topology_toml(&raw)
            .map_err(|e| anyhow::anyhow!("invalid topology TOML {}: {e}", path.display()))?;
        parsed_graph
            .validate(false)
            .map_err(|e| anyhow::anyhow!("topology validation failed {}: {e}", path.display()))?;
        Some((path, parsed_graph))
    } else {
        None
    };

    if json {
        const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
        let topology_json = serde_json::json!({
            "mode": if host_graph.is_single_backing_uma() {
                "uma_direct"
            } else {
                "staged_hetero"
            },
            "memory_policy": eff_policy.as_str(),
            "is_single_backing_uma": host_graph.is_single_backing_uma(),
            "deduplicated_usable_volatile_bytes": host_graph.deduplicated_usable_volatile_bytes(),
            "backing_groups": host_graph.backing_groups.len(),
            "alloc_domains": host_graph.alloc_domains.len(),
            "contention_groups": host_graph.contention_groups.len(),
            "verified_links": host_graph.links.iter().filter(|l| l.verified).count(),
            "tiers": host_graph.backing_groups.iter().map(|b| serde_json::json!({
                "id": b.name,
                "kind": b.kind,
                "usable_bytes": b.usable_bytes(),
                "endurance_budget_bytes_per_day": b.endurance_budget_bytes_per_day,
            })).collect::<Vec<_>>(),
            "validated_file": validated_topology.as_ref().map(|(p, g)| serde_json::json!({
                "path": p,
                "valid": true,
                "is_single_backing_uma": g.is_single_backing_uma(),
                "deduplicated_usable_volatile_bytes": g.deduplicated_usable_volatile_bytes(),
                "backing_groups": g.backing_groups.len(),
                "alloc_domains": g.alloc_domains.len(),
                "contention_groups": g.contention_groups.len(),
                "verified_links": g.links.iter().filter(|l| l.verified).count(),
            })),
        });
        let doc = serde_json::json!({
            "server": server,
            "host": {
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "total_ram_gib": topo.total_reported_bytes as f64 / GIB_F,
                "allocatable_gib": budget.allocatable_bytes() as f64 / GIB_F,
                "reserve_gib": budget.reserve_bytes as f64 / GIB_F,
            },
            "gpu": dev.map(|d| serde_json::json!({
                "adapter": d.profile.name,
                "fingerprint": d.fingerprint,
                "backend": d.profile.backend_name,
                "peak_bandwidth_gbs": d.profile.estimated_bandwidth_gbs,
                "max_alloc_gib": d.max_alloc_bytes as f64 / GIB_F,
            })),
            "wddm": dubu_core::core::WddmMemoryInfo::detect().map(|w| serde_json::json!({
                "avail_phys_bytes": w.avail_phys_bytes,
                "shared_system_bytes": w.dxgi_shared_system_bytes,
                "recommended_commit_pct": w.recommended_commit_limit_pct(),
            })),
            "topology": topology_json,
            "npu": npu,
            "npu_deps": npu_deps,
            "stack_deps": stack_deps,
            "usb4_links": usb4_ifaces,
            "windows_nd2": windows_nd2,
            "workspace": {
                "home_dir": paths.home_dir,
                "config_path": resolved_cfg_path,
                "config_exists": resolved_cfg_path.is_file(),
                "default_model": saved_default_model,
                "installed_models": installed_models,
            },
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    let server_badge = if server.reachable && server.healthy {
        output::status_badge(output::BadgeLevel::Ok, "● running")
    } else if server.reachable {
        output::status_badge(output::BadgeLevel::Warn, "● degraded")
    } else {
        output::status_badge(output::BadgeLevel::Muted, "○ offline")
    };
    let mut server_fields = vec![
        ("Status".to_owned(), server_badge),
        ("URL".to_owned(), server.url.clone()),
    ];
    if server.reachable {
        server_fields.push((
            "Requests".to_owned(),
            format!(
                "{} total  ({} in flight, {}/{} slots free)",
                server.requests_total,
                server.requests_in_flight,
                server.available_request_slots,
                server.max_concurrent_requests
            ),
        ));
        server_fields.push(("Tokens".to_owned(), server.tokens_generated.to_string()));
        if server.npu_gemm_ops > 0
            || server.npu_fallbacks > 0
            || server.npu_measured_gflops > 0.0
            || server.npu_zero_copy_ops > 0
            || server.npu_quant_ops > 0
            || server.npu_fused_ffn_ops > 0
            || server.npu_cpu_moe_ops > 0
        {
            let mut summary = format!(
                "{} ops ({} concurrent, {:.2} TF/s, {} fallback)",
                server.npu_gemm_ops,
                server.npu_concurrent_ops,
                server.npu_measured_gflops / 1000.0,
                server.npu_fallbacks
            );
            if server.npu_zero_copy_ops > 0
                || server.npu_quant_ops > 0
                || server.npu_fused_ffn_ops > 0
                || server.npu_cpu_moe_ops > 0
            {
                summary.push_str(&format!(
                    " [zc={} q={} ffn={} cpu_moe={}]",
                    server.npu_zero_copy_ops,
                    server.npu_quant_ops,
                    server.npu_fused_ffn_ops,
                    server.npu_cpu_moe_ops
                ));
            }
            if server.npu_pack_us > 0
                || server.npu_handoff_us > 0
                || server.npu_exec_us > 0
                || server.npu_unpack_us > 0
            {
                summary.push_str(&format!(
                    " [us pack={} handoff={} exec={} unpack={}]",
                    server.npu_pack_us,
                    server.npu_handoff_us,
                    server.npu_exec_us,
                    server.npu_unpack_us
                ));
            }
            server_fields.push(("NPU offload".to_owned(), summary));
        }
    } else {
        server_fields.push((
            "Start".to_owned(),
            "dubu serve   (or run `dubu` for the interactive TUI)".to_owned(),
        ));
    }

    let mut sections = vec![("Server".to_owned(), server_fields)];
    sections.extend(build_hardware_sections(
        dev,
        Some(npu),
        config_path,
        sets,
        usb4_addr,
        verbose,
    ));
    if let Some((path, g)) = &validated_topology {
        const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
        sections.push((
            "Topology File Validation".to_owned(),
            vec![
                ("Path".to_owned(), path.display().to_string()),
                ("Status".to_owned(), "valid (physical)".to_owned()),
                (
                    "Deduplicated volatile".to_owned(),
                    format!(
                        "{:.2} GiB",
                        g.deduplicated_usable_volatile_bytes() as f64 / GIB_F
                    ),
                ),
                (
                    "Backing groups".to_owned(),
                    g.backing_groups.len().to_string(),
                ),
                (
                    "Alloc domains".to_owned(),
                    g.alloc_domains.len().to_string(),
                ),
                (
                    "Contention groups".to_owned(),
                    g.contention_groups.len().to_string(),
                ),
                (
                    "Verified links".to_owned(),
                    g.links.iter().filter(|l| l.verified).count().to_string(),
                ),
            ],
        ));
    }
    for (i, (title, fields)) in sections.iter().enumerate() {
        if i > 0 {
            println!();
        }
        let borrowed: Vec<(&str, String)> = fields
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        print!("{}", output::render_section(title, &borrowed));
    }
    println!();
    let ws_fields = vec![
        (
            "Config",
            format!(
                "{} ({})",
                resolved_cfg_path.display(),
                if resolved_cfg_path.is_file() {
                    "present"
                } else {
                    "defaults"
                }
            ),
        ),
        (
            "Models",
            format!(
                "{} ({installed_models} installed)",
                paths.model_dir.display()
            ),
        ),
    ];
    print!("{}", output::render_section("Workspace", &ws_fields));
    if !server.models.is_empty() {
        println!();
        let cols =
            [
                output::TableColumn::new("MODEL ID", |m: &crate::server_client::LiveModelInfo| {
                    m.id.clone()
                }),
                output::TableColumn::new("STATE", |m: &crate::server_client::LiveModelInfo| {
                    if m.failed {
                        output::status_badge(output::BadgeLevel::Error, "failed")
                    } else if m.state == "loaded" {
                        output::status_badge(output::BadgeLevel::Ok, "loaded")
                    } else {
                        output::status_badge(output::BadgeLevel::Muted, &m.state)
                    }
                }),
                output::TableColumn::new("CONTEXT", |m: &crate::server_client::LiveModelInfo| {
                    if m.context_length > 0 {
                        output::format_context(m.context_length)
                    } else {
                        "—".to_owned()
                    }
                }),
                output::TableColumn::new("KV BLOCKS", |m: &crate::server_client::LiveModelInfo| {
                    match (m.kv_used_blocks, m.kv_max_blocks) {
                        (Some(u), Some(max)) if max > 0 => format!("{u}/{max}"),
                        _ => "—".to_owned(),
                    }
                }),
            ];
        print!("\n{}", output::bold("Active Server Models\n"));
        print!(
            "{}",
            output::render_table(&server.models, &cols, output::terminal_width())
        );
    }
    let non_ok_stack: Vec<&dubu_npu::npu::DepCheck> = stack_deps
        .gpu_checks
        .iter()
        .chain(stack_deps.host_checks.iter())
        .chain(stack_deps.media_checks.iter())
        .filter(|c| c.status != dubu_npu::npu::DepStatus::Ok)
        .collect();
    if !non_ok_stack.is_empty() {
        println!();
        let dep_fields: Vec<(&str, String)> = non_ok_stack
            .iter()
            .map(|c| {
                let mut msg = format!("[{}] {}", c.status.as_str(), c.detail);
                if let Some(ref h) = c.hint {
                    msg.push_str(&format!(" — {h}"));
                }
                (c.name.as_str(), msg)
            })
            .collect();
        print!(
            "{}",
            output::render_section("Stack Dependencies", &dep_fields)
        );
    }
    if !resolved_cfg_path.is_file() || installed_models == 0 {
        println!("\nTip: run `dubu init --pull` to write dubu.toml and download qwen3-0.6b.");
    }
    if npu_deps.checks.iter().any(|c| {
        c.status != dubu_npu::npu::DepStatus::Ok
            && c.hint.as_deref().is_some_and(|h| h.contains("--fix"))
    }) || !non_ok_stack.is_empty()
    {
        println!(
            "\nTip: run `dubu doctor --fix deps` to adjust host limits and install verified runtime dependencies (controlled by runtime.auto_deps)."
        );
    }
    Ok(())
}

fn run_wddm_fix(percent: Option<u32>, reset: bool) -> Result<()> {
    if reset {
        dubu_core::core::reset_wddm_commit_limit().map_err(|e| anyhow::anyhow!("{e}"))?;
        println!(
            "Cleared HKLM WDDM dxgmms2 commit-limit override. Reboot Windows to restore driver defaults."
        );
        return Ok(());
    }
    let Some(info) = dubu_core::core::WddmMemoryInfo::detect() else {
        bail!("--fix wddm is only supported on Windows hosts");
    };
    let target = percent.unwrap_or_else(|| info.recommended_commit_limit_pct());
    dubu_core::core::apply_wddm_commit_limit_pct(target).map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "Applied HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager SystemPartitionCommitLimitPercentage={target}%. Reboot Windows to take effect."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_formats_table_and_json_include_expected_codecs() -> Result<()> {
        let reg = dubu_core::core::builtin_quant_codecs();
        let table = render_config_formats(reg.all(), false, usize::MAX)?;
        let table_plain = output::strip_ansi(&table);
        let find_line = |name: &str| {
            table_plain
                .lines()
                .find(|line| line.split_whitespace().next() == Some(name))
                .unwrap_or_else(|| panic!("missing table row for {name}:\n{table_plain}"))
        };
        let dq4_line = find_line("dq4");
        assert!(dq4_line.contains("production"), "dq4 line: {dq4_line}");
        let w8a8_line = find_line("w8a8-int8-convrot");
        assert!(
            w8a8_line.contains("production") && w8a8_line.contains("media"),
            "w8a8-int8-convrot line: {w8a8_line}"
        );
        let mxfp4_line = find_line("mxfp4");
        assert!(
            mxfp4_line.contains("experimental"),
            "mxfp4 line: {mxfp4_line}"
        );

        let json_str = render_config_formats(reg.all(), true, usize::MAX)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_str)?;
        let formats = parsed["formats"]
            .as_array()
            .context("formats JSON array missing")?;
        let find_json = |name: &str| {
            formats
                .iter()
                .find(|entry| entry["name"].as_str() == Some(name))
                .unwrap_or_else(|| panic!("missing JSON entry for {name}"))
        };
        assert_eq!(find_json("dq4")["tier"], "production");
        let w8a8 = find_json("w8a8-int8-convrot");
        assert_eq!(w8a8["tier"], "production");
        assert_eq!(w8a8["media_compatible"], true);
        assert_eq!(find_json("mxfp4")["tier"], "experimental");
        Ok(())
    }
}
