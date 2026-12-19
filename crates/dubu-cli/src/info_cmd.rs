use std::path::Path;

use anyhow::Result;
use dubu_core::{MemoryTopology, NpuCapability, StackConfig, UmaMemoryBudget};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;

use crate::parse_kv_dtype;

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

pub(crate) fn cmd_config(dev: &UmaDevice, stack: &StackConfig, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(stack)?);
        return Ok(());
    }
    let ram = MemoryTopology::detect().total_reported_bytes;
    let plan = dev.compute_plan(ram);
    println!("dubu stack config (resolved)");
    println!("  [platform]");
    println!("    auto_size_tier       : {}", plan.size_profile);
    println!("    decode_kernel        : {:?}", plan.decode_kernel_path);
    println!("    prefill_graph        : {:?}", plan.prefill_graph_path);
    println!("    sync_graph           : {:?}", plan.sync_graph_policy);
    println!("    max_safe_prefill     : {}", plan.max_safe_prefill_batch);
    println!("    auto_kv_fallback     : {}", plan.auto_kv_fallback);
    println!(
        "    prefer_ssd_tables    : {}",
        plan.prefer_ssd_offload_tables
    );
    println!("  [engine]");
    println!(
        "    default_max_batch    : {}",
        stack.engine.default_max_batch
    );
    println!(
        "    default_context_len  : {}",
        stack.engine.default_context_len
    );
    println!("    prefer_q8_kv         : {}", stack.engine.prefer_q8_kv);
    println!(
        "    reserve_ram_fraction : {}",
        stack
            .engine
            .reserve_ram_fraction
            .map_or_else(|| "auto".to_owned(), |f| format!("{f:.3}"))
    );
    println!("  [ssd]");
    println!("    mode                 : {:?}", stack.ssd.mode);
    println!(
        "    dram_cache_mib       : {:.1}",
        stack.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("    io_threads           : {}", stack.ssd.io_threads);
    println!(
        "    kv_spill_max_mib     : {:.1}",
        stack.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("  [npu]");
    println!("    mode                 : {}", stack.npu.mode.as_str());
    println!(
        "    preferred_vendor     : {}",
        stack.npu.preferred_vendor.map_or("auto", |v| v.as_str())
    );
    println!("    draft_tokens         : {}", stack.npu.draft_tokens);
    println!(
        "    draft_max_batch      : {}",
        stack.npu.effective_draft_max_batch()
    );
    println!(
        "    ngram_n              : {}",
        stack.npu.effective_ngram_n()
    );
    println!("    prefill_min_batch    : {}", stack.npu.prefill_min_batch);
    println!("    parallel_split       : {}", stack.npu.parallel_split);
    println!("    async_draft          : {}", stack.npu.async_draft);
    println!(
        "    max_npu_ram_mib      : {}",
        stack.npu.max_npu_ram_bytes.map_or_else(
            || "auto".to_owned(),
            |b| format!("{:.1}", b as f64 / (1024.0 * 1024.0))
        )
    );
    if let Some(ref url) = stack.npu.draft_url {
        println!("    draft_url            : {url}");
    }
    println!(
        "    min_speedup_ratio    : {:.2}",
        stack.npu.effective_min_speedup_ratio()
    );
    println!(
        "    max_fallbacks        : {}",
        stack.npu.max_consecutive_fallbacks
    );
    println!(
        "    max_cache_mib        : {:.1}",
        stack.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "    max_concurrent_jobs  : {}",
        stack.npu.effective_max_concurrent_jobs()
    );
    println!("  [server]");
    println!(
        "    max_concurrent_reqs  : {}",
        stack.server.max_concurrent_requests
    );
    println!(
        "    max_loaded_models    : {}",
        stack.server.max_loaded_models
    );
    println!("    max_body_bytes       : {}", stack.server.max_body_bytes);
    println!(
        "    request_timeout_secs : {}",
        stack.server.request_timeout_secs
    );
    println!(
        "    default_max_tokens   : {}",
        stack.server.default_max_tokens
    );
    Ok(())
}

pub(crate) fn cmd_info(
    dev: &UmaDevice,
    stack: Option<&StackConfig>,
    npu_override: Option<&NpuCapability>,
) -> Result<()> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let p = &dev.profile;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = UmaMemoryBudget::for_topology(&topo);
    let plan = dev.compute_plan(ram);
    println!("dubu-engine device info");
    println!("  Adapter          : {}", p.name);
    println!("  Fingerprint      : {}", dev.fingerprint);
    println!("  Backend          : {}", p.backend_name);
    println!("  Target family    : {:?}", p.family);
    println!("  Unified memory   : {}", p.unified_memory);
    println!("  Auto size tier   : {}", plan.size_profile);
    println!("  Decode kernel    : {:?}", plan.decode_kernel_path);
    println!("  Prefill graph    : {:?}", plan.prefill_graph_path);
    println!("  Sync graph       : {:?}", plan.sync_graph_policy);
    println!("  Safe max batch   : {}", plan.max_safe_prefill_batch);
    println!(
        "  Tensor chunk cap : {:.2} GiB",
        plan.chunk_tensors_above_bytes as f64 / GIB_F
    );
    println!(
        "  Device heap cap  : {}",
        plan.device_local_heap_cap_bytes.map_or_else(
            || "none (full UMA)".to_owned(),
            |b| format!("{:.2} GiB", b as f64 / GIB_F)
        )
    );
    println!(
        "  Auto KV fallback : {} (prefer_ssd_tables={})",
        plan.auto_kv_fallback, plan.prefer_ssd_offload_tables
    );
    println!(
        "  Plane / subgroup : {}..{}",
        dev.plane_size_min, p.plane_dim
    );
    println!("  Shared memory    : {} bytes", p.max_shared_mem_bytes);
    println!("  FP16 shader ALU  : {}", dev.supports_f16);
    println!("  WMMA / CMMA f16  : {}", dev.supports_cmma_f16_f32);
    println!("  WMMA / CMMA8 f16 : {}", dev.supports_cmma8_f16_f32);
    println!("  WMMA / CMMA bf16 : {}", dev.supports_cmma_bf16_f32);
    println!("  WMMA / CMMA i8   : {}", dev.supports_cmma_i8_i32);
    println!("  Native DP4A      : {}", dev.supports_native_dp4a);
    println!(
        "  Max buffer alloc : {:.2} GiB",
        dev.max_alloc_bytes as f64 / GIB_F
    );
    println!("  Peak est. BW     : {:.1} GB/s", p.estimated_bandwidth_gbs);
    println!(
        "  LLC / MALL est.  : {:.1} MiB",
        p.last_level_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Detected sys RAM : {:.2} GiB (allocatable {:.2} GiB, reserve {:.2} GiB)",
        ram as f64 / GIB_F,
        budget.allocatable_bytes() as f64 / GIB_F,
        budget.reserve_bytes as f64 / GIB_F,
    );
    println!(
        "  Tuning knobs     : dense_gemv_max_batch={}, q4k_ksplit={}, kv_row_pad={}B, prefer_q8_kv={}",
        p.dense_gemv_max_batch, p.q4k_ksplit, p.kv_row_pad_bytes, p.prefer_q8_kv
    );
    if let Some(wddm) = dubu_core::WindowsWddmMemoryInfo::detect() {
        let vk_cap = wddm.effective_gpu_heap_cap_bytes(&p.backend_name);
        let overflow = wddm.overflow_host_ram_budget_bytes(&p.backend_name);
        println!("dubu-core Windows WDDM memory");
        println!(
            "  Physical RAM     : {:.2} GiB total, {:.2} GiB free",
            wddm.total_phys_bytes as f64 / GIB_F,
            wddm.avail_phys_bytes as f64 / GIB_F,
        );
        println!(
            "  DXGI Shared/Budg : {:.2} GiB shared, {:.2} GiB local budget",
            wddm.dxgi_shared_system_bytes as f64 / GIB_F,
            wddm.dxgi_local_budget_bytes as f64 / GIB_F,
        );
        println!(
            "  Vulkan heap cap  : {} (effective {:.2} GiB, +{:.2} GiB Host-RAM overflow)",
            wddm.vulkan_device_local_heap_bytes.map_or_else(
                || "none".to_owned(),
                |b| format!("{:.2} GiB", b as f64 / GIB_F)
            ),
            vk_cap as f64 / GIB_F,
            overflow as f64 / GIB_F,
        );
        println!(
            "  dxgmms2 override : LimitPct={}, recommended {}% (dubu ops wddm-memory)",
            wddm.registry_commit_limit_pct
                .map_or_else(|| "<unset>".to_owned(), |v| format!("{v}%")),
            wddm.recommended_commit_limit_pct(),
        );
    }
    println!("dubu-core memory topology ({})", topo.source);
    if topo.channels.is_empty() {
        println!("  Channels         : unknown (symmetric UMA fallback)");
    } else {
        let ch_desc: Vec<String> = topo
            .channels
            .iter()
            .map(|c| {
                if c.speed_mts > 0 {
                    format!(
                        "{}: {:.1} GiB @ {} MT/s",
                        c.channel_key,
                        c.capacity_bytes as f64 / GIB_F,
                        c.speed_mts
                    )
                } else {
                    format!(
                        "{}: {:.1} GiB",
                        c.channel_key,
                        c.capacity_bytes as f64 / GIB_F
                    )
                }
            })
            .collect();
        println!(
            "  Channels ({})     : {}",
            topo.populated_channels,
            ch_desc.join(", ")
        );
    }
    if topo.is_asymmetrical {
        println!(
            "  Layout mode      : Asymmetrical (Flex Mode): {:.2} GiB fast interleaved ({:.1} GB/s) + {:.2} GiB slow tail ({:.1} GB/s)",
            topo.fast_interleaved_bytes as f64 / GIB_F,
            topo.peak_interleaved_bandwidth_gbs,
            topo.slow_tail_bytes as f64 / GIB_F,
            topo.peak_tail_bandwidth_gbs,
        );
        println!(
            "  Fast zone usable : {:.2} GiB (after OS headroom); SSD Auto bounds host tables to fast zone",
            topo.fast_zone_allocatable_bytes(budget.reserve_bytes) as f64 / GIB_F,
        );
    } else if topo.peak_interleaved_bandwidth_gbs > 0.0 {
        println!(
            "  Layout mode      : Symmetric {}-channel ({:.1} GB/s peak)",
            topo.populated_channels, topo.peak_interleaved_bandwidth_gbs
        );
    } else {
        println!("  Layout mode      : Symmetric");
    }
    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::probe_npu();
            &probed
        }
    };
    println!("dubu-npu probe");
    println!("  Available        : {}", npu.available);
    println!("  Vendor           : {:?}", npu.vendor);
    println!("  Backend          : {:?}", npu.backend);
    println!("  Device           : {}", npu.device_name);
    println!("  Architecture     : {}", npu.arch_id);
    println!("  Est. peak TOPS   : {:.1}", npu.estimated_tops);
    println!("  Zero-copy UMA    : {:?}", npu.zero_copy);
    if let Some(ref rt) = npu.runtime_path {
        println!("  Runtime path     : {}", rt.display());
    }
    if let Some(ref reason) = npu.unavailable_reason {
        println!("  Note             : {reason}");
    }
    let npu_deps = dubu_npu::check_npu_dependencies();
    println!(
        "dubu-npu dependencies (ready={})",
        if npu_deps.ready { "yes" } else { "no" }
    );
    for check in &npu_deps.checks {
        println!(
            "  [{}] {}: {}",
            check.status.as_str(),
            check.name,
            check.detail
        );
        if let Some(ref hint) = check.hint {
            println!("         fix: {hint}");
        }
    }
    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces();
    println!("dubu-dist usb4 / network");
    println!(
        "  Host             : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    if usb4_ifaces.is_empty() {
        println!(
            "  USB4-IP links    : none detected (use --usb4-addr or DUBU_USB4_IP to override)"
        );
    } else {
        for iface in &usb4_ifaces {
            println!(
                "  USB4-IP link     : {} ({}) ip={} mtu={} speed={:.1} Gbps [{}]",
                iface.name,
                iface.description,
                iface.ipv4,
                iface.mtu,
                iface.link_speed_gbps,
                iface.kind.as_str()
            );
            if let Some(ref adv) = iface.advisory {
                println!("  Advisory         : {adv}");
            }
        }
    }
    if let Some(cfg) = stack {
        println!("dubu stack defaults");
        println!(
            "  Engine           : max_batch={}, ctx={}, kv={}, reserve_ram={}",
            cfg.engine.default_max_batch,
            cfg.engine.default_context_len,
            if cfg.engine.prefer_q8_kv { "q8" } else { "f16" },
            cfg.engine
                .reserve_ram_fraction
                .map_or_else(|| "auto".to_owned(), |f| format!("{:.0}%", f * 100.0))
        );
        println!(
            "  NPU              : mode={}, draft_tokens={}, prefill_min_batch={}, parallel_split={}, max_cache={:.0} MiB",
            cfg.npu.mode.as_str(),
            cfg.npu.draft_tokens,
            cfg.npu.prefill_min_batch,
            cfg.npu.parallel_split,
            cfg.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  SSD              : mode={:?}, cache={:.0} MiB, threads={}, spill={:.0} MiB",
            cfg.ssd.mode,
            cfg.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0),
            cfg.ssd.io_threads,
            cfg.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Server           : max_concurrent={}, max_loaded_models={}, timeout={}s",
            cfg.server.max_concurrent_requests,
            cfg.server.max_loaded_models,
            cfg.server.request_timeout_secs
        );
    }
    Ok(())
}
