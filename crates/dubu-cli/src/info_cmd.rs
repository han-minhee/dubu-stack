use std::path::Path;

use anyhow::Result;
use dubu_core::{MemoryTopology, NpuCapability, StackConfig, UmaMemoryBudget};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;

use crate::{output, parse_kv_dtype};

pub(crate) fn resolve_stack_config(
    dev: &UmaDevice,
    config_path: Option<&Path>,
) -> Result<(StackConfig, NpuCapability)> {
    let npu = dubu_npu::probe_npu();
    let topo = MemoryTopology::detect();
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let default_cfg = dubu_ops::DubuPaths::resolve().config_path;
    let mut stack = match config_path {
        Some(path) => StackConfig::load_from_file(path)?,
        None if default_cfg.is_file() => StackConfig::load_from_file(&default_cfg)?,
        None => StackConfig::for_hardware_with_topology(&dev.profile, &npu, &topo, cores),
    };
    stack.apply_env()?;
    stack.validate()?;
    Ok((stack, npu))
}

pub(crate) fn resolve_kv_dtype(explicit: Option<&str>, prefer_q8_kv: bool) -> Result<KvDType> {
    match explicit {
        Some(s) => parse_kv_dtype(s),
        None => Ok(if prefer_q8_kv {
            KvDType::Q8
        } else {
            KvDType::F16
        }),
    }
}

pub(crate) fn build_config_sections(
    dev: &UmaDevice,
    stack: &StackConfig,
) -> Vec<(String, Vec<(String, String)>)> {
    let ram = MemoryTopology::detect().total_reported_bytes;
    let plan = dev.compute_plan(ram);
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
                    "Sync graph".to_owned(),
                    format!("{:?}", plan.sync_graph_policy),
                ),
                (
                    "Safe max prefill".to_owned(),
                    plan.max_safe_prefill_batch.to_string(),
                ),
                (
                    "Auto KV fallback".to_owned(),
                    plan.auto_kv_fallback.to_string(),
                ),
                (
                    "Prefer SSD tables".to_owned(),
                    plan.prefer_ssd_offload_tables.to_string(),
                ),
            ],
        ),
        (
            "Engine".to_owned(),
            vec![
                (
                    "Default max batch".to_owned(),
                    stack.engine.default_max_batch.to_string(),
                ),
                (
                    "Default context".to_owned(),
                    output::format_context(stack.engine.default_context_len),
                ),
                (
                    "Prefer Q8 KV".to_owned(),
                    stack.engine.prefer_q8_kv.to_string(),
                ),
                (
                    "Reserve RAM".to_owned(),
                    stack
                        .engine
                        .reserve_ram_fraction
                        .map_or_else(|| "auto".to_owned(), |f| format!("{:.1}%", f * 100.0)),
                ),
            ],
        ),
        (
            "SSD Offload".to_owned(),
            vec![
                ("Mode".to_owned(), format!("{:?}", stack.ssd.mode)),
                (
                    "DRAM cache".to_owned(),
                    format!(
                        "{:.1} MiB",
                        stack.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
                ("I/O threads".to_owned(), stack.ssd.io_threads.to_string()),
                (
                    "KV spill max".to_owned(),
                    format!(
                        "{:.1} MiB",
                        stack.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
            ],
        ),
        (
            "NPU".to_owned(),
            vec![
                ("Mode".to_owned(), stack.npu.mode.as_str().to_owned()),
                (
                    "Preferred vendor".to_owned(),
                    stack
                        .npu
                        .preferred_vendor
                        .map_or("auto", |v| v.as_str())
                        .to_owned(),
                ),
                (
                    "Draft tokens".to_owned(),
                    stack.npu.draft_tokens.to_string(),
                ),
                (
                    "Draft max batch".to_owned(),
                    stack.npu.effective_draft_max_batch().to_string(),
                ),
                (
                    "N-gram N".to_owned(),
                    stack.npu.effective_ngram_n().to_string(),
                ),
                (
                    "Prefill min batch".to_owned(),
                    stack.npu.prefill_min_batch.to_string(),
                ),
                (
                    "Parallel split".to_owned(),
                    stack.npu.parallel_split.to_string(),
                ),
                ("Async draft".to_owned(), stack.npu.async_draft.to_string()),
                (
                    "Max NPU RAM".to_owned(),
                    stack.npu.max_npu_ram_bytes.map_or_else(
                        || "auto".to_owned(),
                        |b| format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)),
                    ),
                ),
                (
                    "Min speedup ratio".to_owned(),
                    format!("{:.2}", stack.npu.effective_min_speedup_ratio()),
                ),
                (
                    "Max fallbacks".to_owned(),
                    stack.npu.max_consecutive_fallbacks.to_string(),
                ),
                (
                    "Max cache".to_owned(),
                    format!(
                        "{:.1} MiB",
                        stack.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ),
                (
                    "Max concurrent jobs".to_owned(),
                    stack.npu.effective_max_concurrent_jobs().to_string(),
                ),
            ],
        ),
        (
            "Server".to_owned(),
            vec![
                (
                    "Max concurrent".to_owned(),
                    stack.server.max_concurrent_requests.to_string(),
                ),
                (
                    "Max loaded models".to_owned(),
                    stack.server.max_loaded_models.to_string(),
                ),
                (
                    "Max body bytes".to_owned(),
                    stack.server.max_body_bytes.to_string(),
                ),
                (
                    "Request timeout".to_owned(),
                    format!("{}s", stack.server.request_timeout_secs),
                ),
                (
                    "Default max tokens".to_owned(),
                    stack.server.default_max_tokens.to_string(),
                ),
            ],
        ),
    ]
}

pub(crate) fn cmd_config(dev: &UmaDevice, stack: &StackConfig, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(stack)?);
        return Ok(());
    }
    let sections = build_config_sections(dev, stack);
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

pub(crate) fn build_hardware_sections(
    dev: Option<&UmaDevice>,
    npu_override: Option<&NpuCapability>,
) -> Vec<(String, Vec<(String, String)>)> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = UmaMemoryBudget::for_topology(&topo);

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
                    "Tensor chunk cap".to_owned(),
                    format!("{:.2} GiB", plan.chunk_tensors_above_bytes as f64 / GIB_F),
                ),
                (
                    "Plane / subgroup".to_owned(),
                    format!("{}..{}", dev.plane_size_min, p.plane_dim),
                ),
                (
                    "Shared memory".to_owned(),
                    format!("{} bytes", p.max_shared_mem_bytes),
                ),
                (
                    "FP16 / CMMA / DP4A".to_owned(),
                    format!(
                        "f16={} cmma_f16={} cmma8={} cmma_xmx={} cmma_bf16={} cmma_i8={} dp4a={}",
                        dev.supports_f16,
                        dev.supports_cmma_f16_f32,
                        dev.supports_cmma8_f16_f32,
                        dev.supports_cmma_xmx_f16_f32,
                        dev.supports_cmma_bf16_f32,
                        dev.supports_cmma_i8_i32,
                        dev.supports_native_dp4a
                    ),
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
    if topo.is_asymmetrical {
        mem_fields.push((
            "Layout mode".to_owned(),
            format!(
                "Asymmetrical ({:.2} GiB fast @ {:.1} GB/s + {:.2} GiB tail @ {:.1} GB/s)",
                topo.fast_interleaved_bytes as f64 / GIB_F,
                topo.peak_interleaved_bandwidth_gbs,
                topo.slow_tail_bytes as f64 / GIB_F,
                topo.peak_tail_bandwidth_gbs,
            ),
        ));
    } else if topo.peak_interleaved_bandwidth_gbs > 0.0 {
        mem_fields.push((
            "Layout mode".to_owned(),
            format!(
                "Symmetric {}-channel ({:.1} GB/s peak)",
                topo.populated_channels, topo.peak_interleaved_bandwidth_gbs
            ),
        ));
    }
    if let Some(wddm) = dubu_core::WindowsWddmMemoryInfo::detect() {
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
                "{:.2} GiB (+{:.2} GiB overflow)",
                vk_cap as f64 / GIB_F,
                overflow as f64 / GIB_F
            ),
        ));
    }
    sections.push(("Memory".to_owned(), mem_fields));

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
            "Vendor / Backend".to_owned(),
            format!("{:?} / {:?}", npu.vendor, npu.backend),
        ),
        (
            "Est. peak TOPS".to_owned(),
            format!("{:.1}", npu.estimated_tops),
        ),
    ];
    for check in &npu_deps.checks {
        if !matches!(check.status, dubu_npu::NpuDepStatus::Ok) {
            npu_fields.push((
                format!("Check: {}", check.name),
                format!("[{}] {}", check.status.as_str(), check.detail),
            ));
        }
    }
    sections.push(("NPU".to_owned(), npu_fields));

    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces();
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
                    "{} ({}) ip={} mtu={} {:.1} Gbps [{}]",
                    iface.description,
                    iface.kind.as_str(),
                    iface.ipv4,
                    iface.mtu,
                    iface.link_speed_gbps,
                    iface.kind.as_str()
                ),
            ));
        }
    }
    sections.push(("Cluster & USB4".to_owned(), net_fields));
    sections
}

pub(crate) fn cmd_info_json(
    dev: &UmaDevice,
    stack: &StackConfig,
    npu: &NpuCapability,
) -> Result<()> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let p = &dev.profile;
    let topo = MemoryTopology::detect();
    let budget = UmaMemoryBudget::for_topology(&topo);
    let plan = dev.compute_plan(topo.total_reported_bytes);
    let npu_deps = dubu_npu::check_npu_dependencies();
    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces();
    let doc = serde_json::json!({
        "device": {
            "adapter": p.name,
            "fingerprint": dev.fingerprint,
            "backend": p.backend_name,
            "family": format!("{:?}", p.family),
            "unified_memory": p.unified_memory,
            "size_tier": plan.size_profile,
            "peak_bandwidth_gbs": p.estimated_bandwidth_gbs,
            "max_alloc_gib": dev.max_alloc_bytes as f64 / GIB_F,
            "llc_mib": p.last_level_cache_bytes as f64 / (1024.0 * 1024.0),
            "supports_f16": dev.supports_f16,
            "supports_cmma_f16_f32": dev.supports_cmma_f16_f32,
            "supports_cmma_bf16_f32": dev.supports_cmma_bf16_f32,
            "supports_cmma_i8_i32": dev.supports_cmma_i8_i32,
            "supports_native_dp4a": dev.supports_native_dp4a,
        },
        "memory": {
            "total_gib": topo.total_reported_bytes as f64 / GIB_F,
            "allocatable_gib": budget.allocatable_bytes() as f64 / GIB_F,
            "reserve_gib": budget.reserve_bytes as f64 / GIB_F,
            "source": topo.source,
            "asymmetrical": topo.is_asymmetrical,
            "populated_channels": topo.populated_channels,
        },
        "npu": npu,
        "npu_deps": npu_deps,
        "usb4_links": usb4_ifaces.iter().map(|i| serde_json::json!({
            "name": i.name,
            "description": i.description,
            "ipv4": i.ipv4.to_string(),
            "mtu": i.mtu,
            "speed_gbps": i.link_speed_gbps,
            "kind": i.kind.as_str(),
        })).collect::<Vec<_>>(),
        "stack": stack,
    });
    println!("{}", serde_json::to_string_pretty(&doc)?);
    Ok(())
}

pub(crate) fn cmd_info(
    dev: &UmaDevice,
    stack: Option<&StackConfig>,
    npu_override: Option<&NpuCapability>,
) -> Result<()> {
    let sections = build_hardware_sections(Some(dev), npu_override);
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
    if let Some(cfg) = stack {
        println!();
        let defaults = vec![
            (
                "Engine",
                format!(
                    "batch={}  ctx={}  kv={}  reserve={}",
                    cfg.engine.default_max_batch,
                    output::format_context(cfg.engine.default_context_len),
                    if cfg.engine.prefer_q8_kv { "q8" } else { "f16" },
                    cfg.engine
                        .reserve_ram_fraction
                        .map_or_else(|| "auto".to_owned(), |f| format!("{:.0}%", f * 100.0))
                ),
            ),
            (
                "NPU",
                format!(
                    "mode={}  draft={}  parallel_split={}  cache={:.0} MiB",
                    cfg.npu.mode.as_str(),
                    cfg.npu.draft_tokens,
                    cfg.npu.parallel_split,
                    cfg.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
                ),
            ),
            (
                "SSD",
                format!(
                    "mode={:?}  cache={:.0} MiB  threads={}  spill={:.0} MiB",
                    cfg.ssd.mode,
                    cfg.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0),
                    cfg.ssd.io_threads,
                    cfg.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
                ),
            ),
            (
                "Server",
                format!(
                    "max_concurrent={}  max_loaded={}  timeout={}s",
                    cfg.server.max_concurrent_requests,
                    cfg.server.max_loaded_models,
                    cfg.server.request_timeout_secs
                ),
            ),
        ];
        print!(
            "{}",
            output::render_section("Resolved Stack Defaults", &defaults)
        );
    }
    Ok(())
}
