use std::path::Path;

use anyhow::{Context, Result, bail};
use dubu_core::{
    ClusterStackConfig, ConfigProvenance, ConfigSource, DubuConfig, MemoryBudget, MemoryTopology,
    NpuCapability,
};
use dubu_dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_kernels::Device;
use dubu_kv::KvDType;

use crate::args::DoctorFixArg;
use crate::{output, parse_kv_dtype};

pub(crate) fn resolve_stack_config(
    dev: &Device,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<(DubuConfig, ConfigProvenance, NpuCapability)> {
    let npu = dubu_npu::probe_npu();
    let topo = MemoryTopology::detect();
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let mut stack = DubuConfig::for_hardware_with_topology(&dev.profile, &npu, &topo, cores);
    let mut prov = ConfigProvenance::default();

    let default_cfg = dubu_catalog::Paths::resolve().config_path;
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
    let default_cfg = dubu_catalog::Paths::resolve().config_path;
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
        return parse_kv_dtype(s);
    }
    if !cfg_kv_dtype.eq_ignore_ascii_case("auto") {
        return parse_kv_dtype(cfg_kv_dtype);
    }
    Ok(if prefer_q8_kv {
        KvDType::Q8
    } else {
        KvDType::F16
    })
}

pub(crate) fn build_config_sections(
    dev: &Device,
    stack: &DubuConfig,
    prov: &ConfigProvenance,
) -> Vec<(String, Vec<(String, String)>)> {
    let ram = MemoryTopology::detect().total_reported_bytes;
    let plan = dev.compute_plan(ram);
    let tag = |key: &str| format!("[{}]", prov.get(key).as_str());
    vec![
        (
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
        ),
        (
            "Runtime & Engine".to_owned(),
            vec![
                (
                    "backend".to_owned(),
                    format!("{} {}", stack.runtime.backend, tag("runtime.backend")),
                ),
                (
                    "default_model".to_owned(),
                    format!(
                        "{} {}",
                        stack.runtime.default_model.as_deref().unwrap_or("<none>"),
                        tag("runtime.default_model")
                    ),
                ),
                (
                    "ctx".to_owned(),
                    format!(
                        "{} {}",
                        output::format_context(stack.engine.ctx),
                        tag("engine.ctx")
                    ),
                ),
                (
                    "max_batch".to_owned(),
                    format!("{} {}", stack.engine.max_batch, tag("engine.max_batch")),
                ),
                (
                    "kv_dtype".to_owned(),
                    format!("{} {}", stack.engine.kv_dtype, tag("engine.kv_dtype")),
                ),
                (
                    "speculative".to_owned(),
                    format!(
                        "{} (k={}) {}",
                        stack.engine.speculative.strategy.as_str(),
                        stack.engine.speculative.k,
                        tag("engine.speculative.strategy")
                    ),
                ),
            ],
        ),
        (
            "SSD & NPU".to_owned(),
            vec![
                (
                    "ssd.mode".to_owned(),
                    format!("{} {}", stack.ssd.mode.as_str(), tag("ssd.mode")),
                ),
                (
                    "ssd.cache_mb".to_owned(),
                    format!(
                        "{:.0} MiB",
                        stack.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
                (
                    "npu.mode".to_owned(),
                    format!("{} {}", stack.npu.mode.as_str(), tag("npu.mode")),
                ),
                (
                    "npu.draft_tokens".to_owned(),
                    stack.npu.draft_tokens.to_string(),
                ),
            ],
        ),
        (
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
        ),
    ]
}

pub(crate) fn cmd_config_show(
    dev: &Device,
    stack: &DubuConfig,
    prov: &ConfigProvenance,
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
    Ok(())
}

pub(crate) fn cmd_config_keys(json: bool) -> Result<()> {
    let keys = DubuConfig::schema_keys();
    if json {
        println!("{}", serde_json::to_string_pretty(keys)?);
        return Ok(());
    }
    let cols = [
        output::TableColumn::new("KEY", |k: &&dubu_core::ConfigKeyDoc| k.key.to_owned()),
        output::TableColumn::new("ENV", |k: &&dubu_core::ConfigKeyDoc| k.env.to_owned()),
        output::TableColumn::new("TYPE", |k: &&dubu_core::ConfigKeyDoc| k.kind.to_owned()),
        output::TableColumn::new("DESCRIPTION", |k: &&dubu_core::ConfigKeyDoc| {
            k.description.to_owned()
        }),
    ];
    let refs: Vec<&dubu_core::ConfigKeyDoc> = keys.iter().collect();
    print!(
        "{}",
        output::render_table(&refs, &cols, output::terminal_width())
    );
    Ok(())
}

pub(crate) fn cmd_config_set(
    config_path: Option<&Path>,
    pairs: &[String],
    json: bool,
) -> Result<()> {
    let path = config_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dubu_catalog::Paths::resolve().config_path);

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
        let val = parse_toml_scalar(raw_val.trim());
        insert_nested_toml(&mut doc, &parts, val)?;
    }
    cfg.validate()?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let serialized = toml::to_string_pretty(&doc)?;
    std::fs::write(&path, serialized)
        .with_context(|| format!("write config {}", path.display()))?;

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

pub(crate) fn cmd_config_validate(path: Option<&Path>, json: bool) -> Result<()> {
    let resolved = path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dubu_catalog::Paths::resolve().config_path);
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
    usb4_addr: Option<&str>,
) -> Vec<(String, Vec<(String, String)>)> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = MemoryBudget::for_topology(&topo);

    let mut sections = Vec::new();
    if let Some(dev) = dev {
        let p = &dev.profile;
        let plan = dev.compute_plan(ram);
        sections.push((
            "Device & Compute".to_owned(),
            vec![
                ("Adapter".to_owned(), p.name.clone()),
                ("Fingerprint".to_owned(), dev.fingerprint.clone()),
                ("Backend".to_owned(), p.backend_name.clone()),
                ("Target family".to_owned(), format!("{:?}", p.family)),
                ("Unified memory".to_owned(), p.unified_memory.to_string()),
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
                    "Safe max batch".to_owned(),
                    plan.max_safe_prefill_batch.to_string(),
                ),
                (
                    "Max buffer alloc".to_owned(),
                    format!("{:.2} GiB", dev.max_alloc_bytes as f64 / GIB_F),
                ),
                (
                    "Peak est. BW".to_owned(),
                    format!("{:.1} GB/s", p.estimated_bandwidth_gbs),
                ),
                (
                    "LLC / MALL est.".to_owned(),
                    format!(
                        "{:.1} MiB",
                        p.last_level_cache_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
            ],
        ));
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
    if let Some(wddm) = dubu_core::WddmMemoryInfo::detect() {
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
    sections.push(("Memory".to_owned(), mem_fields));

    let mut mem_cfg = DubuConfig::default();
    let cfg_paths = dubu_catalog::Paths::resolve();
    if cfg_paths.config_path.is_file()
        && let Ok(patch) = DubuConfig::load_toml_patch(&cfg_paths.config_path)
    {
        mem_cfg.merge_partial(patch, None);
    }
    let mut graph = dev
        .map(Device::resource_graph)
        .unwrap_or_else(dubu_topo::discover_host_graph);
    let _ = dubu_core::apply_memory_config_to_graph(&mut graph, &mem_cfg.memory, &mem_cfg.ssd);
    let eff_policy = mem_cfg.memory.effective_policy(&topo);
    let topo_mode = if graph.is_single_backing_uma() {
        "UmaDirectPlan (single physical backing)"
    } else {
        "StagedHeteroPlan"
    };
    let topo_fields = vec![
        ("Mode".to_owned(), topo_mode.to_owned()),
        (
            "Memory policy".to_owned(),
            format!(
                "{} (effective: {})",
                mem_cfg.memory.policy.as_str(),
                eff_policy.as_str()
            ),
        ),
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

    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::probe_npu();
            &probed
        }
    };
    let npu_deps = dubu_npu::check_npu_dependencies();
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
        if !matches!(check.status, dubu_npu::DepStatus::Ok) {
            npu_fields.push((
                format!("Check: {}", check.name),
                format!("[{}] {}", check.status.as_str(), check.detail),
            ));
        }
    }
    sections.push(("NPU".to_owned(), npu_fields));

    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces_with_override(usb4_addr);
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
    sections.push(("Cluster & USB4".to_owned(), net_fields));
    sections
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_doctor(
    dev: Option<&Device>,
    npu_override: Option<&NpuCapability>,
    fix: Option<DoctorFixArg>,
    percent: Option<u32>,
    reset: bool,
    render_device: &str,
    usb4_addr: Option<&str>,
    topology_path: Option<&Path>,
    json: bool,
) -> Result<()> {
    if let Some(fix_kind) = fix {
        return match fix_kind {
            DoctorFixArg::Wddm => run_wddm_fix(percent, reset),
            DoctorFixArg::Ttm => {
                #[cfg(target_os = "linux")]
                {
                    dubu_core::host::linux::check_and_optionally_write_ttm(render_device, !reset)
                        .map_err(|e| anyhow::anyhow!("{e}"))
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = render_device;
                    bail!("--fix ttm is only supported on Linux hosts")
                }
            }
        };
    }

    let paths = dubu_catalog::Paths::resolve();
    let installed_models = dubu_catalog::ModelRegistry::load(&paths.registry_path)
        .map(|r| r.models.len())
        .unwrap_or(0);
    let topo = MemoryTopology::detect();
    let budget = MemoryBudget::for_topology(&topo);
    let npu_deps = dubu_npu::check_npu_dependencies();
    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::probe_npu();
            &probed
        }
    };
    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces_with_override(usb4_addr);
    let mut mem_cfg = DubuConfig::default();
    if paths.config_path.is_file()
        && let Ok(patch) = DubuConfig::load_toml_patch(&paths.config_path)
    {
        mem_cfg.merge_partial(patch, None);
    }
    let mut host_graph = dev
        .map(Device::resource_graph)
        .unwrap_or_else(dubu_topo::discover_host_graph);
    let _ = dubu_core::apply_memory_config_to_graph(&mut host_graph, &mem_cfg.memory, &mem_cfg.ssd);
    let eff_policy = mem_cfg.memory.effective_policy(&topo);
    let validated_topology = if let Some(path) = topology_path {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read topology file {}", path.display()))?;
        let (parsed_graph, _policies) = dubu_topo::parse_topology_toml(&raw)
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
            "wddm": dubu_core::WddmMemoryInfo::detect().map(|w| serde_json::json!({
                "avail_phys_bytes": w.avail_phys_bytes,
                "shared_system_bytes": w.dxgi_shared_system_bytes,
                "recommended_commit_pct": w.recommended_commit_limit_pct(),
            })),
            "topology": topology_json,
            "npu": npu,
            "npu_deps": npu_deps,
            "usb4_links": usb4_ifaces,
            "workspace": {
                "home_dir": paths.home_dir,
                "config_path": paths.config_path,
                "config_exists": paths.config_path.is_file(),
                "installed_models": installed_models,
            },
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    let mut sections = build_hardware_sections(dev, Some(npu), usb4_addr);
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
                paths.config_path.display(),
                if paths.config_path.is_file() {
                    "present"
                } else {
                    "missing"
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
    if !paths.config_path.is_file() || installed_models == 0 {
        println!("\nTip: run `dubu init --pull` to write dubu.toml and download qwen3-0.6b.");
    }
    Ok(())
}

fn run_wddm_fix(percent: Option<u32>, reset: bool) -> Result<()> {
    if reset {
        dubu_core::reset_wddm_commit_limit().map_err(|e| anyhow::anyhow!("{e}"))?;
        println!(
            "Cleared HKLM WDDM dxgmms2 commit-limit override. Reboot Windows to restore driver defaults."
        );
        return Ok(());
    }
    let Some(info) = dubu_core::WddmMemoryInfo::detect() else {
        bail!("--fix wddm is only supported on Windows hosts");
    };
    let target = percent.unwrap_or_else(|| info.recommended_commit_limit_pct());
    dubu_core::apply_wddm_commit_limit_pct(target).map_err(|e| anyhow::anyhow!("{e}"))?;
    println!(
        "Applied HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager SystemPartitionCommitLimitPercentage={target}%. Reboot Windows to take effect."
    );
    Ok(())
}
