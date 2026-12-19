use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use dubu_core::{MemoryTopology, StackConfig, UmaMemoryBudget};
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_ops::{
    ApplianceInitOptions, DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT, DEFAULT_STARTER_MODEL,
    DubuPaths, HubConfig, LocalInitOptions, ModelRegistry, ModelSpec, PullOptions, SetupMode,
    SetupState, format_bytes, init_appliance, init_local, load_catalog_entries,
    load_selected_catalog_local, pull_model, recommend_model, resolve_selected_hub,
};

use crate::fit::{self, FitVerdict};
use crate::output::{self, BadgeLevel, TableColumn};
use crate::server_client::{ServerClient, resolve_server_url};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum InitModeArg {
    Local,
    Appliance,
}

#[derive(Args, Debug, Clone)]
pub struct InitArgs {
    /// Setup target: local CLI/server or Linux Docker Compose appliance
    #[arg(long, value_enum, default_value_t = InitModeArg::Local)]
    pub mode: InitModeArg,
    /// Model alias, Hugging Face repo (owner/repo), or local path to set as default (pass --pull to download)
    #[arg(short = 'm', long)]
    pub model: Option<String>,
    /// Pull the default/selected model immediately during `dubu init`
    #[arg(long, default_value_t = false)]
    pub pull: bool,
    /// Hugging Face catalog repository (default: dubu-stack/catalog, or DUBU_HF_REPO)
    #[arg(long)]
    pub hf_repo: Option<String>,
    /// Hugging Face revision (default: main, or DUBU_HF_REVISION)
    #[arg(long)]
    pub hf_revision: Option<String>,
    /// Hugging Face token (prefer HF_TOKEN env var for non-interactive shells)
    #[arg(long)]
    pub hf_token: Option<String>,
    /// Target directory for `--mode appliance`
    #[arg(long, default_value = "./dubu-appliance")]
    pub dir: PathBuf,
    /// Custom catalog manifest JSON for `--mode appliance`
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Default HTTP server bind host (0.0.0.0 for local, 127.0.0.1 for appliance)
    #[arg(long)]
    pub host: Option<String>,
    /// Default HTTP server port (13828 for local, 8000 for appliance)
    #[arg(long)]
    pub port: Option<u16>,
    /// Include ComfyUI media service directories and env vars (`--mode appliance`)
    #[arg(long, default_value_t = false)]
    pub with_media: bool,
    /// Disable TLS in generated appliance `.env` (`DUBU_TLS=0`)
    #[arg(long, default_value_t = false)]
    pub no_tls: bool,
    /// Skip generating a self-signed loopback TLS certificate with `openssl` (`--mode appliance`)
    #[arg(long, default_value_t = false)]
    pub no_self_signed_tls: bool,
    /// Print the generated appliance API key once (`--mode appliance`)
    #[arg(long, default_value_t = false)]
    pub print_key: bool,
    /// Overwrite existing config, `.env`, or secrets
    #[arg(long, default_value_t = false)]
    pub force: bool,
    /// Emit machine-readable JSON output
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Args, Debug, Clone)]
pub struct PullArgs {
    /// Model alias (`qwen3-0.6b`), HF repo (`owner/repo`), HF file (`owner/repo:file.gguf`), or local path
    #[arg(default_value = DEFAULT_STARTER_MODEL)]
    pub model: String,
    /// Override registered model ID
    #[arg(long)]
    pub id: Option<String>,
    /// Quantization substring filter when pulling an `owner/repo` without specifying a filename (e.g. Q4_K_M)
    #[arg(long)]
    pub quant: Option<String>,
    /// Hugging Face catalog repository override
    #[arg(long)]
    pub hf_repo: Option<String>,
    /// Hugging Face revision override
    #[arg(long)]
    pub hf_revision: Option<String>,
    /// Hugging Face token override
    #[arg(long)]
    pub hf_token: Option<String>,
    /// Optional local `catalog/` directory for profile alias resolution
    #[arg(long)]
    pub catalog_dir: Option<PathBuf>,
    /// Resolve model alias from the remote Hugging Face catalog instead of local `catalog/profiles/`
    #[arg(long, default_value_t = false)]
    pub from_hub: bool,
    /// Suppress download progress output
    #[arg(short = 'q', long, default_value_t = false)]
    pub quiet: bool,
    /// Emit machine-readable JSON output
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Subcommand, Debug, Clone)]
pub enum ModelsAction {
    /// List locally installed models (pass --all to include catalog models)
    List {
        /// Include known catalog models alongside installed ones
        #[arg(long, default_value_t = false)]
        all: bool,
        /// Optional running Dubu server URL to mark loaded models
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Rank catalog models by memory fit and estimated speed on this machine
    Recommend {
        /// Maximum recommendations to show
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show fit, memory breakdown, placement, and path details for a model
    Show {
        id: String,
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List known catalog model aliases and Hugging Face sources
    Catalog {
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Download and verify a model (same as `dubu pull`)
    Pull(PullArgs),
    /// Print the local filesystem path for an installed model ID
    Path { id: String },
    /// Remove an installed model from the registry (and delete cached files unless --keep-files)
    #[command(visible_alias = "rm")]
    Remove {
        id: String,
        #[arg(long, default_value_t = false)]
        keep_files: bool,
    },
}

#[derive(Args, Debug, Clone)]
pub struct UpArgs {
    /// Installed model ID, catalog alias, HF spec (`owner/repo`), or local GGUF path
    pub model: Option<String>,
    /// Pull the model automatically if it is not yet installed locally
    #[arg(long, default_value_t = false)]
    pub pull: bool,
    /// Bind host override (defaults to dubu.json or 0.0.0.0)
    #[arg(long)]
    pub host: Option<String>,
    /// Bind port override (defaults to dubu.json or 13828)
    #[arg(long)]
    pub port: Option<u16>,
    /// Context length override
    #[arg(long)]
    pub ctx: Option<usize>,
    /// Max decode batch override
    #[arg(long)]
    pub max_batch: Option<usize>,
    /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
    #[arg(long)]
    pub kv_dtype: Option<String>,
    /// Disable weight SoA repacking on load
    #[arg(long, default_value_t = false)]
    pub no_repack: bool,
    /// Lazy-load model on first request instead of at startup
    #[arg(long, default_value_t = false)]
    pub lazy: bool,
    /// Hugging Face catalog repository override when --pull is used
    #[arg(long)]
    pub hf_repo: Option<String>,
    /// Hugging Face revision override when --pull is used
    #[arg(long)]
    pub hf_revision: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct DoctorArgs {
    /// Emit machine-readable JSON
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

pub fn resolve_model_input(input: &Path) -> PathBuf {
    if input.exists() {
        return input.to_path_buf();
    }
    if let Some(raw) = input.to_str() {
        let paths = DubuPaths::resolve();
        if let Ok(reg) = ModelRegistry::load(&paths.registry_path)
            && let Some(resolved) = reg.resolve_path(raw)
        {
            return resolved;
        }
    }
    input.to_path_buf()
}

pub fn resolve_run_target(
    explicit_model: Option<PathBuf>,
    explicit_prompt: Option<String>,
    positional: Vec<String>,
) -> Result<(PathBuf, String)> {
    let mut pos = positional.into_iter();
    let (model_opt, prompt_opt) = match (explicit_model, explicit_prompt) {
        (Some(m), Some(p)) => (Some(m), Some(p)),
        (Some(m), None) => (Some(m), pos.next()),
        (None, Some(p)) => (pos.next().map(PathBuf::from), Some(p)),
        (None, None) => {
            let first = pos.next();
            let second = pos.next();
            match (first, second) {
                (Some(m), Some(p)) => (Some(PathBuf::from(m)), Some(p)),
                (Some(p), None) | (None, Some(p)) => (None, Some(p)),
                (None, None) => (None, None),
            }
        }
    };

    let prompt = match prompt_opt {
        Some(p) => p,
        None => {
            use std::io::{IsTerminal, Read};
            if !std::io::stdin().is_terminal() {
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                let trimmed = buf.trim().to_owned();
                if trimmed.is_empty() {
                    bail!("missing prompt. Try:\n  dubu run \"Hello!\"\n  dubu chat");
                }
                trimmed
            } else {
                bail!(
                    "missing prompt. Try:\n  dubu run \"Hello!\"\n  dubu run <model> \"Hello!\"\n  dubu chat"
                );
            }
        }
    };

    let model = match model_opt {
        Some(m) => resolve_model_input(&m),
        None => {
            let paths = DubuPaths::resolve();
            let state = SetupState::load(&paths.state_path).ok().flatten();
            let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
            let chosen = state
                .and_then(|s| reg.resolve_path(&s.default_model))
                .or_else(|| reg.models.values().next().map(|m| m.primary_path.clone()));
            match chosen {
                Some(path) => path,
                None => bail!(
                    "no model installed yet. Download the starter model with:\n  dubu pull {DEFAULT_STARTER_MODEL}\nOr pass `-m <path>`."
                ),
            }
        }
    };
    Ok((model, prompt))
}

pub async fn run_status(url: Option<&str>, json: bool, backend_arg: &str) -> Result<()> {
    let resolved_url = resolve_server_url(url);
    let client = ServerClient::new(resolved_url.clone());
    let server = client.fetch_status().await;
    let hw = fit::probe_hardware_snapshot(backend_arg);
    let paths = DubuPaths::resolve();
    let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    let state = SetupState::load(&paths.state_path).ok().flatten();

    if json {
        let doc = serde_json::json!({
            "server": server,
            "hardware": hw,
            "workspace": {
                "home_dir": paths.home_dir,
                "config_exists": paths.config_path.is_file(),
                "state_exists": paths.state_path.is_file(),
                "default_model": state.as_ref().map(|s| s.default_model.clone()),
                "installed_models": reg.models.len(),
            }
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    let server_badge = if server.reachable && server.healthy {
        output::status_badge(BadgeLevel::Ok, "● running")
    } else if server.reachable {
        output::status_badge(BadgeLevel::Warn, "● degraded")
    } else {
        output::status_badge(BadgeLevel::Muted, "○ offline")
    };
    let mut server_fields = vec![("Status", server_badge), ("URL", server.url.clone())];
    if server.reachable {
        server_fields.push((
            "Requests",
            format!(
                "{} total  ({} in flight, {}/{} slots free)",
                server.requests_total,
                server.requests_in_flight,
                server.available_request_slots,
                server.max_concurrent_requests
            ),
        ));
        server_fields.push(("Tokens", server.tokens_generated.to_string()));
    } else {
        server_fields.push((
            "Start",
            "dubu up   (or run `dubu` for the interactive TUI)".to_owned(),
        ));
    }
    print!("{}", output::render_section("Server", &server_fields));

    println!();
    let hw_fields = vec![
        ("Adapter", format!("{} ({})", hw.adapter, hw.backend)),
        (
            "Memory",
            format!(
                "{:.1} GiB RAM  ({:.1} GiB allocatable, tier {})",
                hw.total_ram_gib, hw.allocatable_gib, hw.size_tier
            ),
        ),
        (
            "NPU",
            if hw.npu_ready {
                format!("{} ({:.0} TOPS)", hw.npu_device, hw.npu_tops)
            } else {
                output::dim("none active (GPU fallback)")
            },
        ),
        (
            "Models",
            format!(
                "{} installed  ({})",
                reg.models.len(),
                paths.model_dir.display()
            ),
        ),
    ];
    print!(
        "{}",
        output::render_section("Hardware & Workspace", &hw_fields)
    );

    if !server.models.is_empty() {
        println!();
        let cols = [
            TableColumn::new("MODEL ID", |m: &crate::server_client::LiveModelInfo| {
                m.id.clone()
            }),
            TableColumn::new("STATE", |m: &crate::server_client::LiveModelInfo| {
                if m.failed {
                    output::status_badge(BadgeLevel::Error, "failed")
                } else if m.state == "loaded" {
                    output::status_badge(BadgeLevel::Ok, "loaded")
                } else {
                    output::status_badge(BadgeLevel::Muted, &m.state)
                }
            }),
            TableColumn::new("CONTEXT", |m: &crate::server_client::LiveModelInfo| {
                if m.context_length > 0 {
                    output::format_context(m.context_length)
                } else {
                    "—".to_owned()
                }
            }),
            TableColumn::new(
                "KV BLOCKS",
                |m: &crate::server_client::LiveModelInfo| match (m.kv_used_blocks, m.kv_max_blocks)
                {
                    (Some(u), Some(max)) if max > 0 => format!("{u}/{max}"),
                    _ => "—".to_owned(),
                },
            ),
        ];
        print!("{}", output::bold("Active Server Models\n"));
        print!(
            "{}",
            output::render_table(&server.models, &cols, output::terminal_width())
        );
    }
    Ok(())
}

pub fn run_init(args: InitArgs, backend_arg: &str) -> Result<()> {
    let hub = HubConfig::from_env(
        args.hf_repo.as_deref(),
        args.hf_revision.as_deref(),
        None,
        args.hf_token.as_deref(),
    )?;

    match args.mode {
        InitModeArg::Appliance => {
            let paths = DubuPaths::resolve();
            let host = args.host.unwrap_or_else(|| "127.0.0.1".to_owned());
            let port = args.port.unwrap_or(8000);
            let report = init_appliance(&ApplianceInitOptions {
                dir: args.dir,
                hf_repo: hub.repo.clone(),
                hf_revision: hub.revision.clone(),
                manifest: args.manifest,
                image: std::env::var("DUBU_IMAGE").unwrap_or_else(|_| "dubu:local".to_owned()),
                bind_ip: host.clone(),
                port,
                with_media: args.with_media,
                tls: !args.no_tls,
                self_signed_tls: !args.no_self_signed_tls,
                print_key: args.print_key,
                force: args.force,
            })?;
            let state = SetupState {
                schema: 1,
                mode: SetupMode::Appliance,
                hf_repo: hub.repo,
                hf_revision: hub.revision,
                model_dir: paths.model_dir,
                config_path: paths.config_path,
                default_model: args
                    .model
                    .unwrap_or_else(|| DEFAULT_STARTER_MODEL.to_owned()),
                host,
                port,
                appliance_dir: Some(report.dir.clone()),
            };
            if !paths.state_path.exists() || args.force {
                state.save(&paths.state_path)?;
            }
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!("Dubu appliance workspace initialized:");
            println!("  Directory : {}", report.dir.display());
            println!("  Env file  : {}", report.env_file.display());
            println!("  Manifest  : {}", report.manifest_path.display());
            println!("  API key   : {}", report.api_key_path.display());
            if let Some(preview) = &report.api_key_preview {
                println!("  Key value : {preview}");
            }
            println!(
                "  TLS       : {}",
                if report.tls_enabled {
                    if report.tls_cert_generated {
                        "enabled (self-signed cert generated)"
                    } else {
                        "enabled"
                    }
                } else {
                    "disabled (DUBU_TLS=0)"
                }
            );
            for w in &report.warnings {
                eprintln!("Warning: {w}");
            }
            println!("\nNext steps:");
            for step in &report.next_steps {
                println!("  {step}");
            }
            Ok(())
        }
        InitModeArg::Local => {
            let paths = DubuPaths::resolve();
            let topo = MemoryTopology::detect();
            let budget = UmaMemoryBudget::for_topology(&topo);
            let alloc_gib = budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gib = topo.total_reported_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

            let (adapter_name, backend_name, stack) = probe_stack_best_effort(backend_arg, &topo);
            let npu_deps = dubu_npu::check_npu_dependencies();
            let stack_json = serde_json::to_value(&stack)?;
            let mut catalog = load_catalog_entries(None);
            catalog.push(dubu_ops::hub::built_in_starter_entry());
            let rec = recommend_model(alloc_gib, &catalog);

            let selected_spec_str = args.model.clone().unwrap_or_else(|| rec.starter.clone());
            let should_pull = args.pull;

            let mut pulled = None;
            let mut default_model = selected_spec_str.clone();
            if should_pull {
                let spec = ModelSpec::parse(&selected_spec_str)?;
                let outcome = pull_model(&spec, &hub, &paths, &PullOptions::default())?;
                default_model = outcome.id.clone();
                pulled = Some(outcome);
            }

            let report = init_local(
                &paths,
                &LocalInitOptions {
                    hf_repo: hub.repo.clone(),
                    hf_revision: hub.revision.clone(),
                    default_model: default_model.clone(),
                    host: args.host.unwrap_or_else(|| DEFAULT_SERVER_HOST.to_owned()),
                    port: args.port.unwrap_or(DEFAULT_SERVER_PORT),
                    force: args.force,
                },
                &stack_json,
            )?;

            if args.json {
                let out = serde_json::json!({
                    "setup": report,
                    "hardware": {
                        "adapter": adapter_name,
                        "backend": backend_name,
                        "total_ram_gib": total_gib,
                        "allocatable_gib": alloc_gib,
                    },
                    "npu_deps": npu_deps,
                    "recommendation": rec,
                    "pulled": pulled,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
                return Ok(());
            }

            println!("Dubu local setup complete:");
            println!(
                "  Hardware      : {adapter_name} ({backend_name}), {total_gib:.1} GiB RAM ({alloc_gib:.1} GiB allocatable)"
            );
            println!(
                "  Config file   : {} ({})",
                report.config_path.display(),
                if report.config_written {
                    "written"
                } else {
                    "kept existing"
                }
            );
            println!("  State file    : {}", report.state_path.display());
            println!("  Model dir     : {}", report.model_dir.display());
            println!(
                "  HF catalog    : {}@{}",
                report.hf_repo, report.hf_revision
            );
            println!("  Recommended   : {} ({})", rec.recommended, rec.reason);
            println!(
                "  NPU deps      : {}",
                if npu_deps.ready {
                    format!("{} ready", npu_deps.detected_npus)
                } else {
                    "none active (GPU fallback)".to_owned()
                }
            );
            for check in &npu_deps.checks {
                if !matches!(check.status, dubu_npu::NpuDepStatus::Ok) {
                    println!(
                        "                  [{}] {}: {}",
                        check.status.as_str(),
                        check.name,
                        check.detail
                    );
                    if let Some(ref hint) = check.hint {
                        println!("                  fix: {hint}");
                    }
                }
            }
            if let Some(p) = pulled {
                println!(
                    "  Pulled model  : {} ({}, {})",
                    p.id,
                    format_bytes(p.total_bytes),
                    p.primary_path.display()
                );
                println!("\nStart serving:");
                println!("  dubu up");
            } else {
                println!("\nNext steps:");
                println!("  dubu pull {default_model}");
                println!("  dubu up");
            }
            Ok(())
        }
    }
}

fn probe_stack_best_effort(
    backend_arg: &str,
    topo: &MemoryTopology,
) -> (String, String, StackConfig) {
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let npu = dubu_npu::probe_npu();
    if let Ok(pref) = BackendPreference::parse(backend_arg)
        && let Ok(dev) = UmaDevice::init(pref)
    {
        let stack = StackConfig::for_hardware_with_topology(&dev.profile, &npu, topo, cores);
        return (
            dev.profile.name.clone(),
            dev.profile.backend_name.clone(),
            stack,
        );
    }
    (
        "CPU / fallback".to_owned(),
        "cpu".to_owned(),
        StackConfig::default(),
    )
}

pub fn run_doctor(args: DoctorArgs, backend_arg: &str) -> Result<()> {
    let paths = DubuPaths::resolve();
    let topo = MemoryTopology::detect();
    let budget = UmaMemoryBudget::for_topology(&topo);
    let alloc_gib = budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = topo.total_reported_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let (adapter_name, backend_name, _) = probe_stack_best_effort(backend_arg, &topo);
    let npu = dubu_npu::probe_npu();
    let npu_deps = dubu_npu::check_npu_dependencies();
    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces();
    let installed_models = ModelRegistry::load(&paths.registry_path)
        .map(|r| r.models.len())
        .unwrap_or(0);

    if args.json {
        let out = serde_json::json!({
            "host": {
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "total_ram_gib": total_gib,
                "allocatable_gib": alloc_gib,
            },
            "gpu": {
                "adapter": adapter_name,
                "backend": backend_name,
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
                "advisory": i.advisory,
            })).collect::<Vec<_>>(),
            "workspace": {
                "home_dir": paths.home_dir,
                "config_exists": paths.config_path.is_file(),
                "state_exists": paths.state_path.is_file(),
                "registry_exists": paths.registry_path.is_file(),
                "installed_models": installed_models,
            },
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!(
        "Dubu dependency check ({} / {})",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("\nCompute & RAM:");
    println!(
        "  [ok]   GPU backend: {} ({}) | {:.1} GiB RAM ({:.1} GiB allocatable)",
        adapter_name, backend_name, total_gib, alloc_gib
    );

    println!(
        "\ndubu-npu runtime (ready={}):",
        if npu_deps.ready { "yes" } else { "no" }
    );
    for check in &npu_deps.checks {
        println!(
            "  [{:<7}] {}: {}",
            check.status.as_str(),
            check.name,
            check.detail
        );
        if let Some(ref hint) = check.hint {
            println!("            fix: {hint}");
        }
    }

    println!("\nUSB4 / Cluster links:");
    if usb4_ifaces.is_empty() {
        println!("  [warn   ] No USB4-IP links detected (optional for single-host use)");
    } else {
        for iface in &usb4_ifaces {
            println!(
                "  [ok     ] {} ({}) ip={} mtu={} speed={:.1} Gbps [{}]",
                iface.name,
                iface.description,
                iface.ipv4,
                iface.mtu,
                iface.link_speed_gbps,
                iface.kind.as_str()
            );
            if let Some(ref adv) = iface.advisory {
                println!("            note: {adv}");
            }
        }
    }

    println!("\nWorkspace:");
    println!(
        "  [{}] config : {}",
        if paths.config_path.is_file() {
            "ok     "
        } else {
            "missing"
        },
        paths.config_path.display()
    );
    println!(
        "  [{}] models : {} ({installed_models} installed)",
        if installed_models > 0 {
            "ok     "
        } else {
            "warn   "
        },
        paths.model_dir.display()
    );
    if !paths.config_path.is_file() || installed_models == 0 {
        println!("\nRun `dubu init --pull` to write config.json and download qwen3-0.6b.");
    }
    Ok(())
}

pub fn run_pull(args: PullArgs) -> Result<()> {
    let paths = DubuPaths::resolve();
    let hub = HubConfig::from_env(
        args.hf_repo.as_deref(),
        args.hf_revision.as_deref(),
        None,
        args.hf_token.as_deref(),
    )?;
    let spec = ModelSpec::parse(&args.model)?;
    let outcome = pull_model(
        &spec,
        &hub,
        &paths,
        &PullOptions {
            id_override: args.id,
            quant: args.quant,
            catalog_dir: args.catalog_dir,
            from_hub: args.from_hub,
            quiet: args.quiet || args.json,
        },
    )?;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
        return Ok(());
    }

    let status = if outcome.already_installed {
        "Verified cached model"
    } else {
        "Installed model"
    };
    println!("{status}: {}", outcome.id);
    println!("  Source : {}@{}", outcome.repo, outcome.revision);
    println!("  Size   : {}", format_bytes(outcome.total_bytes));
    println!("  Path   : {}", outcome.primary_path.display());
    println!("\nRun or serve:");
    println!("  dubu up {}", outcome.id);
    println!(
        "  dubu run -m {} -p \"The capital of France is\" -n 16",
        outcome.id
    );
    Ok(())
}

pub async fn run_models(action: Option<ModelsAction>, backend_arg: &str) -> Result<()> {
    let paths = DubuPaths::resolve();
    match action.unwrap_or(ModelsAction::List {
        all: false,
        url: None,
        json: false,
    }) {
        ModelsAction::Pull(pull_args) => {
            tokio::task::spawn_blocking(move || run_pull(pull_args)).await?
        }
        ModelsAction::List { all, url, json } => {
            let reg = ModelRegistry::load(&paths.registry_path)?;
            let hw = fit::probe_hardware_snapshot(backend_arg);
            let live_status = ServerClient::new(resolve_server_url(url.as_deref()))
                .fetch_status()
                .await;
            let assessments = fit::collect_model_assessments(&hw, None, &live_status.models);
            let filtered: Vec<_> = if all {
                assessments
            } else {
                assessments
                    .into_iter()
                    .filter(|m| m.installed || m.loaded)
                    .collect()
            };
            if json {
                if all {
                    println!("{}", serde_json::to_string_pretty(&filtered)?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&reg)?);
                }
                return Ok(());
            }
            if filtered.is_empty() {
                println!("No models installed in {}.", paths.model_dir.display());
                println!("Try:");
                println!("  dubu models recommend");
                println!("  dubu pull {DEFAULT_STARTER_MODEL}");
                println!("  dubu models list --all");
                return Ok(());
            }
            let cols = [
                TableColumn::new("MODEL ID", |m: &fit::ModelAssessment| {
                    if m.recommended {
                        format!("{} *", m.id)
                    } else {
                        m.id.clone()
                    }
                }),
                TableColumn::new("SIZE", |m: &fit::ModelAssessment| {
                    m.size_gib
                        .map(|g| format!("{g:.1} GiB"))
                        .unwrap_or_else(|| "—".to_owned())
                }),
                TableColumn::new("FIT", |m: &fit::ModelAssessment| match &m.verdict {
                    FitVerdict::FitsInUma => output::status_badge(BadgeLevel::Ok, "Fits in UMA"),
                    FitVerdict::StreamsFromSsd { .. } => {
                        output::status_badge(BadgeLevel::Warn, "SSD stream")
                    }
                    FitVerdict::DoesNotFit { .. } => {
                        output::status_badge(BadgeLevel::Error, "Too large")
                    }
                }),
                TableColumn::new("EST. SPEED", |m: &fit::ModelAssessment| {
                    output::format_speed(m.est_decode_tok_s)
                }),
                TableColumn::new("STATE", |m: &fit::ModelAssessment| {
                    if m.loaded {
                        output::status_badge(BadgeLevel::Ok, "loaded")
                    } else if m.installed {
                        "installed".to_owned()
                    } else {
                        output::dim("catalog")
                    }
                }),
                TableColumn::new("SOURCE", |m: &fit::ModelAssessment| m.source.clone()),
            ];
            print!(
                "{}",
                output::render_table(&filtered, &cols, output::terminal_width())
            );
            Ok(())
        }
        ModelsAction::Recommend {
            limit,
            catalog_dir,
            json,
        } => {
            let hw = fit::probe_hardware_snapshot(backend_arg);
            let mut rows = fit::collect_generation_assessments(&hw, catalog_dir.as_deref(), &[]);
            rows.truncate(limit.max(1));
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "hardware": hw,
                        "models": rows,
                    }))?
                );
                return Ok(());
            }
            println!(
                "{}",
                output::dim(&format!(
                    "Hardware: {} ({}) · {:.1} GiB allocatable · est. {:.0} GB/s",
                    hw.adapter, hw.backend, hw.allocatable_gib, hw.peak_bandwidth_gbs
                ))
            );
            println!();
            let cols = [
                TableColumn::new("MODEL ID", |m: &fit::ModelAssessment| {
                    if m.recommended {
                        format!("{} *", m.id)
                    } else {
                        m.id.clone()
                    }
                }),
                TableColumn::new("SIZE", |m: &fit::ModelAssessment| {
                    m.size_gib
                        .map(|g| format!("{g:.1} GiB"))
                        .unwrap_or_else(|| "—".to_owned())
                }),
                TableColumn::new("EST. SPEED", |m: &fit::ModelAssessment| {
                    output::format_speed(m.est_decode_tok_s)
                }),
                TableColumn::new("CONTEXT", |m: &fit::ModelAssessment| {
                    m.context
                        .map(output::format_context)
                        .unwrap_or_else(|| "—".to_owned())
                }),
                TableColumn::new("PLACEMENT", |m: &fit::ModelAssessment| match &m.verdict {
                    FitVerdict::FitsInUma => {
                        output::status_badge(BadgeLevel::Ok, &m.placement_label)
                    }
                    FitVerdict::StreamsFromSsd { .. } => {
                        output::status_badge(BadgeLevel::Warn, &m.placement_label)
                    }
                    FitVerdict::DoesNotFit { .. } => {
                        output::status_badge(BadgeLevel::Error, &m.placement_label)
                    }
                }),
                TableColumn::new("STATE", |m: &fit::ModelAssessment| {
                    if m.installed {
                        output::status_badge(BadgeLevel::Ok, "installed")
                    } else {
                        output::dim("pullable")
                    }
                }),
            ];
            print!(
                "{}",
                output::render_table(&rows, &cols, output::terminal_width())
            );
            if let Some(rec) = rows.iter().find(|m| m.recommended) {
                println!(
                    "\n{}",
                    output::dim(&format!(
                        "* Recommended pick for this machine. Pull with: dubu pull {}",
                        rec.id
                    ))
                );
            }
            Ok(())
        }
        ModelsAction::Show {
            id,
            catalog_dir,
            url,
            json,
        } => {
            let hw = fit::probe_hardware_snapshot(backend_arg);
            let live_status = ServerClient::new(resolve_server_url(url.as_deref()))
                .fetch_status()
                .await;
            let assessments =
                fit::collect_model_assessments(&hw, catalog_dir.as_deref(), &live_status.models);
            let item = assessments
                .into_iter()
                .find(|m| m.id.eq_ignore_ascii_case(&id))
                .with_context(|| {
                    format!("unknown model '{id}' (try `dubu models recommend` or `dubu models list --all`)")
                })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&item)?);
                return Ok(());
            }
            let fit_text = match &item.verdict {
                FitVerdict::FitsInUma => {
                    output::status_badge(BadgeLevel::Ok, &item.placement_label)
                }
                FitVerdict::StreamsFromSsd { .. } => {
                    output::status_badge(BadgeLevel::Warn, &item.placement_label)
                }
                FitVerdict::DoesNotFit { .. } => {
                    output::status_badge(BadgeLevel::Error, &item.placement_label)
                }
            };
            let mut fields = vec![
                ("Model ID", item.id.clone()),
                ("Kind", item.kind.clone()),
                (
                    "Status",
                    if item.loaded {
                        output::status_badge(BadgeLevel::Ok, "loaded on server")
                    } else if item.installed {
                        output::status_badge(BadgeLevel::Ok, "installed locally")
                    } else {
                        output::dim("not downloaded")
                    },
                ),
                (
                    "Size",
                    item.size_gib
                        .map(|g| format!("{g:.2} GiB"))
                        .unwrap_or_else(|| "unknown".to_owned()),
                ),
                (
                    "Context",
                    item.context
                        .map(output::format_context)
                        .unwrap_or_else(|| "default".to_owned()),
                ),
                ("Est. decode", output::format_speed(item.est_decode_tok_s)),
                ("Source", item.source.clone()),
            ];
            if let Some(ref p) = item.primary_path {
                fields.push(("Path", p.display().to_string()));
            }
            print!("{}", output::render_section(&item.id, &fields));
            println!();
            let placement = vec![
                ("Verdict", fit_text),
                ("Weights", format!("{:.2} GiB", item.weights_gib)),
                ("KV est.", format!("{:.2} GiB", item.kv_est_gib)),
                ("Overhead", format!("{:.2} GiB", item.overhead_gib)),
                ("Allocatable", format!("{:.2} GiB", hw.allocatable_gib)),
            ];
            print!("{}", output::render_section("Placement", &placement));
            println!();
            if item.installed {
                println!(
                    "{}",
                    output::dim(&format!(
                        "Serve with: dubu up {}   Chat with: dubu chat {}",
                        item.id, item.id
                    ))
                );
            } else {
                println!(
                    "{}",
                    output::dim(&format!("Download with: dubu pull {}", item.id))
                );
            }
            Ok(())
        }
        ModelsAction::Catalog { catalog_dir, json } => {
            let hub = resolve_selected_hub(&paths, None, None)?;
            let snapshot = load_selected_catalog_local(&paths, catalog_dir.as_deref(), &hub);
            let has_local_catalog = !snapshot.entries.is_empty();
            let mut entries = snapshot.entries;
            if entries.is_empty() {
                entries.push(dubu_ops::hub::built_in_starter_entry());
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
                return Ok(());
            }
            let cols = [
                TableColumn::new("MODEL ID", |e: &dubu_ops::CatalogModelEntry| e.id.clone()),
                TableColumn::new("KIND", |e: &dubu_ops::CatalogModelEntry| e.kind.clone()),
                TableColumn::new("EST. SIZE", |e: &dubu_ops::CatalogModelEntry| {
                    e.approx_gib
                        .map(|g| format!("{g:.1} GiB"))
                        .unwrap_or_else(|| "—".to_owned())
                }),
                TableColumn::new("SOURCE", |e: &dubu_ops::CatalogModelEntry| {
                    e.files
                        .first()
                        .and_then(|f| f.repo.as_deref())
                        .unwrap_or(dubu_ops::DEFAULT_HF_REPO)
                        .to_owned()
                }),
            ];
            print!(
                "{}",
                output::render_table(&entries, &cols, output::terminal_width())
            );
            if !has_local_catalog {
                eprintln!(
                    "Note: no local catalog/profiles/ found; showing built-in starter model. Set DUBU_HF_REPO or pass --catalog-dir / --from-hub to inspect catalog models."
                );
            }
            Ok(())
        }
        ModelsAction::Path { id } => {
            let reg = ModelRegistry::load(&paths.registry_path)?;
            let path = reg
                .resolve_path(&id)
                .with_context(|| format!("model '{id}' is not installed (run `dubu pull {id}`)"))?;
            println!("{}", path.display());
            Ok(())
        }
        ModelsAction::Remove { id, keep_files } => {
            let mut reg = ModelRegistry::load(&paths.registry_path)?;
            let removed = reg
                .remove(&id, !keep_files)?
                .with_context(|| format!("model '{id}' is not installed"))?;
            reg.save(&paths.registry_path)?;
            println!(
                "Removed '{}' ({})",
                removed.id,
                if keep_files {
                    "registry entry only"
                } else {
                    "registry entry and files deleted"
                }
            );
            Ok(())
        }
    }
}

pub struct PreparedUp {
    pub model_id: String,
    pub model_path: PathBuf,
    pub host: String,
    pub port: u16,
}

pub fn prepare_up(args: &UpArgs) -> Result<PreparedUp> {
    let paths = DubuPaths::resolve();
    let state = SetupState::load(&paths.state_path)?;
    if let Some(ref st) = state
        && st.mode == SetupMode::Appliance
        && args.model.is_none()
        && let Some(ref app_dir) = st.appliance_dir
    {
        bail!(
            "dubu is configured in appliance mode at {}. Start it with `dubu-deploy compose --root deploy/compose --env-file {}/.env --profile head up -d head`, or pass a model to `dubu up <model>` to serve locally.",
            app_dir.display(),
            app_dir.display()
        );
    }

    let host = args
        .host
        .clone()
        .or_else(|| state.as_ref().map(|s| s.host.clone()))
        .unwrap_or_else(|| DEFAULT_SERVER_HOST.to_owned());
    let port = args
        .port
        .or_else(|| state.as_ref().map(|s| s.port))
        .unwrap_or(DEFAULT_SERVER_PORT);

    let reg = ModelRegistry::load(&paths.registry_path)?;
    let requested = args
        .model
        .clone()
        .or_else(|| state.as_ref().map(|s| s.default_model.clone()))
        .or_else(|| reg.models.keys().next().cloned())
        .unwrap_or_else(|| DEFAULT_STARTER_MODEL.to_owned());

    let local_candidate = PathBuf::from(&requested);
    if local_candidate.is_file() {
        let model_id = local_candidate
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dubu-model")
            .to_owned();
        return Ok(PreparedUp {
            model_id,
            model_path: local_candidate,
            host,
            port,
        });
    }

    if let Some(path) = reg.resolve_path(&requested) {
        return Ok(PreparedUp {
            model_id: requested,
            model_path: path,
            host,
            port,
        });
    }

    if args.pull {
        let hub = HubConfig::from_env(
            args.hf_repo.as_deref(),
            args.hf_revision.as_deref(),
            None,
            None,
        )?;
        let spec = ModelSpec::parse(&requested)?;
        let outcome = pull_model(&spec, &hub, &paths, &PullOptions::default())?;
        return Ok(PreparedUp {
            model_id: outcome.id,
            model_path: outcome.primary_path,
            host,
            port,
        });
    }

    bail!(
        "model '{requested}' is not installed yet. Run:\n  dubu pull {requested}\n  dubu up {requested}\nOr pass --pull to download it automatically."
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{Cli, Commands};
    use clap::Parser;

    #[test]
    fn canonical_setup_commands_parse_without_aliases() -> Result<()> {
        let a = Cli::try_parse_from([
            "dubu",
            "init",
            "--mode",
            "appliance",
            "--no-tls",
            "--no-self-signed-tls",
        ])?;
        assert!(matches!(
            a.command,
            Some(Commands::Init(InitArgs {
                mode: InitModeArg::Appliance,
                no_tls: true,
                no_self_signed_tls: true,
                ..
            }))
        ));
        assert!(Cli::try_parse_from(["dubu", "setup"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "start"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "check-deps"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "init", "--no-pull"]).is_err());

        let b = Cli::try_parse_from(["dubu", "pull", "Qwen/Qwen3-0.6B-GGUF", "--quant", "Q8_0"])?;
        assert!(matches!(
            b.command,
            Some(Commands::Pull(PullArgs { quant: Some(_), .. }))
        ));
        let c = Cli::try_parse_from(["dubu", "models", "catalog"])?;
        assert!(matches!(
            c.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Catalog { .. })
            })
        ));
        let d = Cli::try_parse_from(["dubu", "up", "--pull", "--port", "9090"])?;
        assert!(matches!(
            d.command,
            Some(Commands::Up(UpArgs {
                pull: true,
                port: Some(9090),
                ..
            }))
        ));
        let e = Cli::try_parse_from(["dubu", "doctor", "--json"])?;
        assert!(matches!(
            e.command,
            Some(Commands::Doctor(DoctorArgs { json: true }))
        ));
        let bare = Cli::try_parse_from(["dubu"])?;
        assert!(bare.command.is_none());
        let st = Cli::try_parse_from(["dubu", "status", "--json"])?;
        assert!(matches!(
            st.command,
            Some(Commands::Status { json: true, .. })
        ));
        let rec = Cli::try_parse_from(["dubu", "models", "recommend", "--limit", "5"])?;
        assert!(matches!(
            rec.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Recommend { limit: 5, .. })
            })
        ));
        let show = Cli::try_parse_from(["dubu", "models", "show", "qwen3-0.6b"])?;
        assert!(matches!(
            show.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Show { .. })
            })
        ));
        let comp = Cli::try_parse_from(["dubu", "completion", "powershell"])?;
        assert!(matches!(comp.command, Some(Commands::Completion { .. })));
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_setup_paths_do_not_panic_inside_tokio_runtime() {
        let missing = std::env::temp_dir().join("dubu-nonexistent-model-fixture.gguf");
        let pull_args = PullArgs {
            model: missing.to_string_lossy().into_owned(),
            id: None,
            quant: None,
            hf_repo: Some("dubu-stack/catalog".to_owned()),
            hf_revision: Some("main".to_owned()),
            hf_token: None,
            catalog_dir: None,
            from_hub: false,
            quiet: true,
            json: false,
        };
        let res = tokio::task::spawn_blocking(move || run_pull(pull_args))
            .await
            .unwrap();
        assert!(res.is_err());

        let up_args = UpArgs {
            model: Some(missing.to_string_lossy().into_owned()),
            pull: false,
            host: None,
            port: None,
            ctx: None,
            max_batch: None,
            kv_dtype: None,
            no_repack: false,
            lazy: false,
            hf_repo: None,
            hf_revision: None,
        };
        let res_up = tokio::task::spawn_blocking(move || prepare_up(&up_args))
            .await
            .unwrap();
        assert!(res_up.is_err());
    }
}
