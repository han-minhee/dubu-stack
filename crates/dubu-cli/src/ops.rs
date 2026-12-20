use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Subcommand;
use dubu_ops::{check_release_readiness, prepare_heretic_study, verify_catalog};

#[derive(Subcommand, Debug)]
pub enum OpsAction {
    /// Compile the checkout into a new Hugging Face catalog directory
    CatalogBuild {
        output: PathBuf,
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Resolve a pinned pipeline lock and optionally install its files
    CatalogResolve {
        /// Read a local registry alongside registry.json.sha256 instead of fetching from the Hub
        #[arg(long)]
        registry: Option<PathBuf>,
        pipeline: String,
        #[arg(long)]
        adapter: Option<String>,
        /// Private per-account cache directory. Omit for a download-free preview.
        #[arg(long)]
        install: Option<PathBuf>,
    },
    /// Prepare a deterministic Heretic study directory from OR-Bench Hard
    HereticPrep {
        output: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// Dubu generation ID. Selects a pinned Transformers source, not its GGUF.
        #[arg(long, conflicts_with = "config")]
        model: Option<String>,
        /// Local Transformers Safetensors directory (required for converted Mistral 5 Nano).
        #[arg(long, requires = "model")]
        checkpoint: Option<PathBuf>,
    },
    /// Verify checked-in recipes, profiles, media locks, and Heretic config
    CatalogVerify {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Verify unified workspace crate versions, cosign public key, and catalog
    ReleaseCheck {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Inspect local USB4 / Thunderbolt P2P IP interfaces and heterogeneous cluster readiness
    NetCheck {
        /// Optional explicit USB4/Thunderbolt IPv4 override (or `DUBU_USB4_IP`)
        #[arg(long)]
        usb4_addr: Option<String>,
    },
    /// Inspect or configure the Windows WDDM GPU shared-memory commit limit (`dxgmms2`)
    WddmMemory {
        /// Target WDDM shared-memory commit percentage of physical RAM (50..=95)
        #[arg(long)]
        percent: Option<u32>,
        /// Write `SystemPartitionCommitLimitPercentage` to HKLM registry (Administrator + reboot)
        #[arg(long)]
        apply: bool,
        /// Remove the WDDM `dxgmms2` commit-limit registry override (Administrator + reboot)
        #[arg(long)]
        reset: bool,
    },
}

pub fn run_ops_command(action: OpsAction) -> Result<()> {
    match action {
        OpsAction::CatalogBuild { root, output } => {
            dubu_ops::hub::bundle::publish_files(&root, &output)
        }
        OpsAction::CatalogResolve {
            registry,
            pipeline,
            adapter,
            install,
        } => {
            use dubu_ops::hub::bundle::Registry;
            let bundle = match registry {
                Some(path) => Registry::open(&path)?,
                None => Registry::fetch(&dubu_ops::HubConfig::from_env(None, None, None, None)?)?,
            };
            let lock = bundle.resolve(&pipeline, adapter.as_slice())?;
            if let Some(home) = install {
                println!("{}", lock.install(&home)?.display());
            } else {
                println!("{}", serde_json::to_string_pretty(&lock)?);
            }
            Ok(())
        }
        OpsAction::HereticPrep {
            output,
            seed,
            csv,
            config,
            model,
            checkpoint,
        } => {
            let receipt = if let Some(id) = model {
                if matches!(id.as_str(), "deepseek-4-1-flash" | "mistral-5-nano") {
                    eprintln!(
                        "Experimental: {id} requires a Transformers build with its architecture. See docs/heretic.md."
                    );
                }
                dubu_ops::prepare_catalog_heretic_study(
                    &output,
                    seed,
                    csv.as_deref(),
                    &id,
                    checkpoint.as_deref(),
                )?
            } else {
                prepare_heretic_study(&output, seed, csv.as_deref(), config.as_deref())?
            };
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(())
        }
        OpsAction::CatalogVerify { root } => {
            let report = verify_catalog(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!("catalog verification failed: {}", report.errors.join("; "));
            }
            Ok(())
        }
        OpsAction::ReleaseCheck { root } => {
            let report = check_release_readiness(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!(
                    "release readiness check failed: {}",
                    report.errors.join("; ")
                );
            }
            Ok(())
        }
        OpsAction::NetCheck { usb4_addr } => {
            let ifaces =
                dubu_dist::net::discover_usb4_interfaces_with_override(usb4_addr.as_deref());
            let hostname = dubu_dist::net::local_hostname("unknown");
            let mut advisories: Vec<String> =
                ifaces.iter().filter_map(|i| i.advisory.clone()).collect();
            if ifaces.is_empty() {
                advisories.push(
                    "No active USB4/Thunderbolt P2P IPv4 interface found; heterogeneous runs will use LAN TCP unless --usb4-addr or DUBU_USB4_IP is set".to_owned(),
                );
            } else if cfg!(target_os = "windows") {
                advisories.push(
                    "If hosting rank 0 directly on the Windows USB4NET IP, allow dubu.exe through Windows Defender Firewall (Public/Private), or bootstrap over LAN (--transport auto) for automatic bidirectional USB4-IP upgrade".to_owned(),
                );
            }
            let sample_ip = ifaces
                .first()
                .map(|i| i.ipv4.to_string())
                .unwrap_or_else(|| "<HEAD_IP>".to_owned());
            let report = serde_json::json!({
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "hostname": hostname,
                "usb4_interfaces": ifaces,
                "default_usb4_stripes": dubu_dist::net::default_stripe_count(true),
                "advisories": advisories,
                "example_head": format!("dubu serve --model model.gguf --dist-mode auto --transport auto --layer-split auto --world-size 2 --rank 0 --bootstrap {sample_ip}:42100"),
                "example_worker": format!("dubu worker --model model.gguf --dist-mode auto --transport auto --layer-split auto --world-size 2 --rank 1 --bootstrap {sample_ip}:42100"),
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        OpsAction::WddmMemory {
            percent,
            apply,
            reset,
        } => run_wddm_memory_cmd(percent, apply, reset),
    }
}

fn run_wddm_memory_cmd(percent: Option<u32>, apply: bool, reset: bool) -> Result<()> {
    if apply && reset {
        bail!("--apply and --reset are mutually exclusive");
    }
    if reset {
        dubu_core::reset_wddm_commit_limit().map_err(|e| anyhow::anyhow!("{e}"))?;
        println!(
            "Cleared HKLM WDDM dxgmms2 commit-limit override. Reboot Windows to restore driver defaults."
        );
        return Ok(());
    }
    let Some(info) = dubu_core::WindowsWddmMemoryInfo::detect() else {
        if apply {
            bail!("WDDM dxgmms2 registry configuration is only supported on Windows hosts");
        }
        println!("Windows WDDM memory probe is only active on Windows hosts.");
        return Ok(());
    };

    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let rec_pct = info.recommended_commit_limit_pct();
    let vk_cap = info.effective_gpu_heap_cap_bytes("wgpu");
    let overflow = info.overflow_host_ram_budget_bytes("wgpu");

    if apply {
        let target = percent.unwrap_or(rec_pct);
        dubu_core::apply_wddm_commit_limit_pct(target).map_err(|e| anyhow::anyhow!("{e}"))?;
        println!(
            "Applied HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager SystemPartitionCommitLimitPercentage={target}%."
        );
        println!(
            "Reboot Windows for dxgmms2.sys to expand the GPU shared commit limit (~{:.2} GiB target on {:.2} GiB RAM).",
            (info.total_phys_bytes as f64 * (target as f64 / 100.0)) / GIB_F,
            info.total_phys_bytes as f64 / GIB_F,
        );
        return Ok(());
    }

    println!("Windows WDDM GPU Memory Status");
    println!(
        "  Adapter               : {}",
        info.dxgi_adapter_name.as_deref().unwrap_or("<unknown>")
    );
    println!(
        "  Physical RAM          : {:.2} GiB total, {:.2} GiB free",
        info.total_phys_bytes as f64 / GIB_F,
        info.avail_phys_bytes as f64 / GIB_F,
    );
    println!(
        "  DXGI Shared / Local   : {:.2} GiB shared, {:.2} GiB dedicated video, {:.2} GiB local budget ({:.2} GiB used)",
        info.dxgi_shared_system_bytes as f64 / GIB_F,
        info.dxgi_dedicated_video_bytes as f64 / GIB_F,
        info.dxgi_local_budget_bytes as f64 / GIB_F,
        info.dxgi_local_usage_bytes as f64 / GIB_F,
    );
    println!(
        "  Vulkan DEVICE_LOCAL   : {} (safe GPU heap cap {:.2} GiB)",
        info.vulkan_device_local_heap_bytes.map_or_else(
            || "<unavailable>".to_owned(),
            |b| format!("{:.2} GiB", b as f64 / GIB_F)
        ),
        vk_cap as f64 / GIB_F,
    );
    println!(
        "  Host-RAM overflow cap : +{:.2} GiB usable outside WDDM heap without reboot",
        overflow as f64 / GIB_F,
    );
    println!(
        "  dxgmms2 registry      : LimitPct={}, LimitMaxPct={} (recommended {}%)",
        info.registry_commit_limit_pct
            .map_or_else(|| "<unset>".to_owned(), |v| format!("{v}%")),
        info.registry_commit_limit_max_pct
            .map_or_else(|| "<unset>".to_owned(), |v| format!("{v}%")),
        rec_pct,
    );
    println!(
        "  To expand OS WDDM cap : run elevated `dubu ops wddm-memory --apply --percent {rec_pct}` (or .\\scripts\\windows\\configure-wddm-memory.ps1 -Apply) then reboot."
    );
    Ok(())
}
