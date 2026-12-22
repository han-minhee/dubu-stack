use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use dubu_catalog::{
    ApplianceInitOptions, DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT, DEFAULT_STARTER_MODEL,
    HubConfig, LocalInitOptions, ModelRegistry, ModelSpec, Paths, PullOptions, format_bytes,
    init_appliance, init_local, load_catalog_entries, pull_model, recommend_model,
};
use dubu_core::{DubuConfig, MemoryBudget, MemoryTopology};
use dubu_kernels::{BackendPreference, Device};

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
    },
    /// Rank catalog models by memory fit and estimated speed on this machine
    Recommend {
        /// Maximum recommendations to show
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
    },
    /// Show fit, memory breakdown, placement, and path details for a model
    Show {
        id: String,
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        #[arg(long)]
        url: Option<String>,
    },
    /// Remove an installed model from the registry (and delete cached files unless --keep-files)
    Rm {
        id: String,
        #[arg(long, default_value_t = false)]
        keep_files: bool,
    },
    /// Print the local filesystem path for an installed model ID
    Path { id: String },
    /// Ahead-of-time repack a GGUF model into a zero-copy `.dubu-cache` sidecar
    Repack { model: PathBuf },
    /// Verify staged ComfyUI media model and LoRA SHA-256 digests against models.json
    Verify {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value = dubu_media::DEFAULT_LOCK_PATH)]
        lock: PathBuf,
        #[arg(long = "model")]
        models: Vec<String>,
        /// Filter verification to a single modality (`image`, `video`, `tts`, `stt`)
        #[arg(long)]
        modality: Option<String>,
    },
}

pub fn resolve_model_input(input: &Path) -> PathBuf {
    if input.exists() {
        return input.to_path_buf();
    }
    if let Some(raw) = input.to_str() {
        let paths = Paths::resolve();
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
            let paths = Paths::resolve();
            let saved = DubuConfig::load_toml_patch(&paths.config_path).ok();
            let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
            let chosen = saved
                .and_then(|s| s.runtime?.default_model)
                .and_then(|id| reg.resolve_path(&id))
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
    let paths = Paths::resolve();
    let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    let saved = DubuConfig::load_toml_patch(&paths.config_path).ok();

    if json {
        let doc = serde_json::json!({
            "server": server,
            "hardware": hw,
            "workspace": {
                "home_dir": paths.home_dir,
                "config_exists": paths.config_path.is_file(),
                "default_model": saved.as_ref().and_then(|s| s.runtime.as_ref()?.default_model.clone()),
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
            "dubu serve   (or run `dubu` for the interactive TUI)".to_owned(),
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

pub fn run_init(args: InitArgs, backend_arg: &str, json: bool, _quiet: bool) -> Result<()> {
    let hub = HubConfig::from_env(
        args.hf_repo.as_deref(),
        args.hf_revision.as_deref(),
        None,
        args.hf_token.as_deref(),
    )?;

    match args.mode {
        InitModeArg::Appliance => {
            let host = args.host.unwrap_or_else(|| "127.0.0.1".to_owned());
            let port = args.port.unwrap_or(8000);
            let report = init_appliance(&ApplianceInitOptions {
                dir: args.dir,
                hf_repo: hub.repo.clone(),
                hf_revision: hub.revision.clone(),
                profile: args
                    .manifest
                    .as_ref()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
                    .or_else(|| Some("28gb".to_owned())),
                image: std::env::var("DUBU_IMAGE").unwrap_or_else(|_| "dubu:local".to_owned()),
                bind_ip: host,
                port,
                with_media: args.with_media,
                tls: !args.no_tls,
                self_signed_tls: !args.no_self_signed_tls,
                print_key: args.print_key,
                force: args.force,
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            println!("Dubu appliance workspace initialized:");
            println!("  Directory : {}", report.dir.display());
            println!("  Config    : {}", report.config_path.display());
            println!("  Env file  : {}", report.env_file.display());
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
            let paths = Paths::resolve();
            let topo = MemoryTopology::detect();
            let budget = MemoryBudget::for_topology(&topo);
            let alloc_gib = budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gib = topo.total_reported_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

            let (adapter_name, backend_name, stack) = probe_stack_best_effort(backend_arg, &topo);
            let npu_deps = dubu_npu::check_npu_dependencies();
            let mut catalog = load_catalog_entries(None);
            catalog.push(dubu_catalog::hub::built_in_starter_entry());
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
                &stack,
            )?;

            if json {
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
                if !matches!(check.status, dubu_npu::DepStatus::Ok) {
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
                println!("  dubu serve");
            } else {
                println!("\nNext steps:");
                println!("  dubu pull {default_model}");
                println!("  dubu serve");
            }
            Ok(())
        }
    }
}

fn probe_stack_best_effort(
    backend_arg: &str,
    topo: &MemoryTopology,
) -> (String, String, DubuConfig) {
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let npu = dubu_npu::probe_npu();
    if let Ok(pref) = BackendPreference::parse(backend_arg)
        && let Ok(dev) = Device::init(pref)
    {
        let stack = DubuConfig::for_hardware_with_topology(&dev.profile, &npu, topo, cores);
        return (
            dev.profile.name.clone(),
            dev.profile.backend_name.clone(),
            stack,
        );
    }
    (
        "CPU / fallback".to_owned(),
        "cpu".to_owned(),
        DubuConfig::default(),
    )
}

pub fn run_pull(args: PullArgs, json: bool, quiet: bool) -> Result<()> {
    let paths = Paths::resolve();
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
            quiet: quiet || json,
        },
    )?;

    if json {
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
    println!("  dubu serve {}", outcome.id);
    println!(
        "  dubu run -m {} -p \"The capital of France is\" -n 16",
        outcome.id
    );
    Ok(())
}

pub async fn run_models(
    action: Option<ModelsAction>,
    backend_arg: &str,
    json: bool,
    _quiet: bool,
) -> Result<()> {
    let paths = Paths::resolve();
    match action.unwrap_or(ModelsAction::List {
        all: false,
        url: None,
    }) {
        ModelsAction::List { all, url } => {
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
        ModelsAction::Recommend { limit, catalog_dir } => {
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
                        "Serve with: dubu serve {}   Chat with: dubu chat {}",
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
        ModelsAction::Path { id } => {
            let reg = ModelRegistry::load(&paths.registry_path)?;
            let path = reg
                .resolve_path(&id)
                .with_context(|| format!("model '{id}' is not installed (run `dubu pull {id}`)"))?;
            println!("{}", path.display());
            Ok(())
        }
        ModelsAction::Rm { id, keep_files } => {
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
        ModelsAction::Repack { model } => {
            let dev = Device::init(BackendPreference::parse(backend_arg)?)?;
            let resolved = resolve_model_input(&model);
            let summary = dubu_quant::repack_model(&dev, &resolved)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "model": resolved,
                        "arch": format!("{:?}", summary.arch),
                        "layers": summary.n_layers,
                        "gpu_bytes": summary.total_gpu_bytes,
                        "elapsed_secs": summary.elapsed_secs,
                    }))?
                );
            } else {
                println!(
                    "Repacked {:?} ({} layers, {:.2} MiB GPU resident) in {:.2} s",
                    summary.arch,
                    summary.n_layers,
                    summary.total_gpu_bytes as f64 / (1024.0 * 1024.0),
                    summary.elapsed_secs
                );
            }
            Ok(())
        }
        ModelsAction::Verify {
            root,
            lock,
            models,
            modality,
        } => {
            let lock_data = dubu_media::load_lock(&lock)?;
            let selected: Vec<String> = if let Some(mod_filter) = modality.as_deref() {
                lock_data
                    .models
                    .iter()
                    .filter(|(id, entry)| {
                        entry.modality_str() == mod_filter
                            && (models.is_empty() || models.contains(id))
                    })
                    .map(|(id, _)| id.clone())
                    .collect()
            } else {
                models
            };
            let filter = (!selected.is_empty()).then_some(selected.as_slice());
            let report = dubu_media::verify_model_root(&root, &lock_data, filter)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!(
                    "{} media artifact verification failures",
                    report.failure_count
                );
            }
            Ok(())
        }
    }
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
        assert!(Cli::try_parse_from(["dubu", "up"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "check-deps"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "init", "--no-pull"]).is_err());

        let b = Cli::try_parse_from([
            "dubu",
            "--quiet",
            "--json",
            "pull",
            "Qwen/Qwen3-0.6B-GGUF",
            "--quant",
            "Q8_0",
        ])?;
        assert!(b.quiet && b.json);
        assert!(matches!(
            b.command,
            Some(Commands::Pull(PullArgs { quant: Some(_), .. }))
        ));
        let rm = Cli::try_parse_from(["dubu", "models", "rm", "qwen3-0.6b", "--keep-files"])?;
        assert!(matches!(
            rm.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Rm {
                    keep_files: true,
                    ..
                })
            })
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
        let bare = Cli::try_parse_from(["dubu"])?;
        assert!(bare.command.is_none());
        let st = Cli::try_parse_from(["dubu", "--json", "status"])?;
        assert!(st.json && matches!(st.command, Some(Commands::Status { .. })));
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_pull_does_not_panic_inside_tokio_runtime() {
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
        };
        let res = tokio::task::spawn_blocking(move || run_pull(pull_args, false, true))
            .await
            .unwrap();
        assert!(res.is_err());
    }
}
