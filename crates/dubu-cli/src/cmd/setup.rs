use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
#[cfg(feature = "cluster")]
use dubu_catalog::catalog::{ApplianceInitOptions, init_appliance};
use dubu_catalog::catalog::{
    DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT, DEFAULT_STARTER_MODEL, HubConfig, LocalInitOptions,
    ModelRegistry, ModelSpec, Paths, PullOptions, format_bytes, hub::discover_catalog, init_local,
    pull_model, recommend_model,
};
use dubu_core::core::{DubuConfig, MemoryBudget, MemoryTopology};
use dubu_kernels::kernels::{BackendPreference, Device};

use crate::fit::{self, FitVerdict};
use crate::output::{self, BadgeLevel, TableColumn};
use crate::server_client::configured_client;

impl std::fmt::Debug for InitArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InitArgs").finish_non_exhaustive()
    }
}

#[derive(Args, Clone)]
pub struct InitArgs {
    /// Model alias, Hugging Face repo (owner/repo), or local path to set as default
    pub model: Option<String>,
    /// Pull the default/selected model immediately during `dubu init`
    #[arg(long, default_value_t = false)]
    pub pull: bool,
    /// Download and verify pinned NPU runtime dependencies during `dubu init`
    #[arg(long, default_value_t = false)]
    pub setup_npu: bool,
    /// Skip automatic host-limit adjustment and verified runtime dependency setup
    #[arg(long, default_value_t = false)]
    pub no_auto_deps: bool,
    /// Default HTTP server bind host (127.0.0.1)
    #[arg(long)]
    pub host: Option<String>,
    /// Default HTTP server port (13828)
    #[arg(long)]
    pub port: Option<u16>,
    /// Overwrite existing config
    #[arg(long, default_value_t = false)]
    pub force: bool,
}

impl std::fmt::Debug for ApplianceInitArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApplianceInitArgs").finish_non_exhaustive()
    }
}

#[derive(Args, Clone)]
pub struct ApplianceInitArgs {
    /// Target directory for the generated appliance workspace
    #[arg(long, default_value = "./dubu-deploy")]
    pub dir: PathBuf,
    /// Custom catalog manifest JSON for appliance setup
    #[arg(long)]
    pub manifest: Option<PathBuf>,
    /// Default HTTP server bind host (127.0.0.1)
    #[arg(long)]
    pub host: Option<String>,
    /// Default HTTP server port (8000)
    #[arg(long)]
    pub port: Option<u16>,
    /// Include ComfyUI media service directories and env vars
    #[arg(long, default_value_t = false)]
    pub with_media: bool,
    /// Skip writing TLS certificate paths in generated appliance config
    #[arg(long, default_value_t = false)]
    pub no_tls: bool,
    /// Skip generating a self-signed loopback TLS certificate with `openssl`
    #[arg(long, default_value_t = false)]
    pub no_self_signed_tls: bool,
    /// Print the generated appliance API key once
    #[arg(long, default_value_t = false)]
    pub print_key: bool,
    /// Overwrite existing config, `.env`, or secrets
    #[arg(long, default_value_t = false)]
    pub force: bool,
}

impl std::fmt::Debug for PullArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PullArgs").finish_non_exhaustive()
    }
}

#[derive(Args, Clone)]
pub struct PullArgs {
    /// Model alias (`qwen3-0.6b`), HF repo (`owner/repo`), HF file (`owner/repo:file.gguf`), or local path
    #[arg(default_value = DEFAULT_STARTER_MODEL)]
    pub model: String,
    /// Override registered model ID
    #[arg(long)]
    pub id: Option<String>,
    /// Quantization or profile substring filter when pulling an `owner/repo` (e.g. Q4_K_M, 20gb)
    #[arg(long)]
    pub quant: Option<String>,
    /// Resolve model alias from the remote Hugging Face catalog instead of local `catalog/profiles/`
    #[arg(long, default_value_t = false)]
    pub from_hub: bool,
}

#[derive(Args, Clone, Debug, Default)]
pub struct ModelMatrixFilters {
    /// Show only uncensored / abliterated models
    #[arg(long, default_value_t = false)]
    pub uncensored: bool,
    /// Show only standard (non-uncensored) models
    #[arg(long, default_value_t = false)]
    pub standard: bool,
    /// Show only models that fit in UMA or stream from SSD on this host
    #[arg(long, default_value_t = false)]
    pub fit: bool,
    /// Show locked media models (image/video/tts/stt) from catalog/media/models.json
    #[arg(long, default_value_t = false)]
    pub media: bool,
    /// Show only locally installed or loaded models
    #[arg(long, default_value_t = false)]
    pub installed: bool,
    /// Include all known catalog models alongside installed ones
    #[arg(long, default_value_t = false)]
    pub all: bool,
    /// Filter by size tier substring (e.g. 20gb, 28gb, 100gb)
    #[arg(long)]
    pub tier: Option<String>,
    /// Filter by modality (`image`, `video`, `tts`, `stt`, `generation`, `embedding`)
    #[arg(long)]
    pub modality: Option<String>,
}

#[derive(Subcommand, Debug, Clone)]
pub enum ModelsAction {
    /// Download and verify a model from Hugging Face or the catalog
    Pull(PullArgs),
    /// Matrix view of models (standard/uncensored/media, tiers, fit badges, hints)
    List {
        #[command(flatten)]
        filters: ModelMatrixFilters,
    },
    /// Rank catalog models by memory fit and estimated speed on this machine
    Fit {
        /// Maximum recommendations to show
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Show fit, memory breakdown, placement, and path details for a model
    Show {
        id: String,
        /// Print only the local filesystem path for an installed model ID
        #[arg(long, default_value_t = false)]
        path: bool,
    },
    /// Remove an installed model from the registry (and delete cached files unless --keep-files)
    Rm {
        id: String,
        #[arg(long, default_value_t = false)]
        keep_files: bool,
    },
    /// Verify checked-in catalog manifests (default) or staged media lock files (--media-root)
    Verify {
        /// Catalog repository root to verify
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Staged ComfyUI media model root to verify against models.json
        #[arg(long)]
        media_root: Option<PathBuf>,
        #[arg(long, default_value = dubu_core::core::media_lock::DEFAULT_LOCK_PATH)]
        lock: PathBuf,
        #[arg(long = "model")]
        models: Vec<String>,
        /// Filter media verification to a single modality (`image`, `video`, `tts`, `stt`)
        #[arg(long)]
        modality: Option<String>,
    },
    /// Compile the checkout catalog into a Hugging Face catalog bundle directory
    Build {
        output: PathBuf,
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Resolve a pinned pipeline lock and optionally install its files
    Resolve {
        pipeline: String,
        #[arg(long)]
        registry: Option<PathBuf>,
        #[arg(long)]
        adapter: Option<String>,
        #[arg(long)]
        install: Option<PathBuf>,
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
    let pos_len = positional.len();
    let mut pos = positional.into_iter();
    let (model_opt, prompt_opt) = match (explicit_model, explicit_prompt) {
        (Some(m), Some(p)) => {
            if pos_len != 0 {
                bail!("unexpected extra arguments. Usage: dubu run [-m <model>] [-p <prompt>]");
            }
            (Some(m), Some(p))
        }
        (Some(m), None) => {
            if pos_len > 1 {
                bail!("unexpected extra arguments. Usage: dubu run -m <model> \"<prompt>\"");
            }
            (Some(m), pos.next())
        }
        (None, Some(p)) => {
            if pos_len > 1 {
                bail!("unexpected extra arguments. Usage: dubu run <model> -p \"<prompt>\"");
            }
            (pos.next().map(PathBuf::from), Some(p))
        }
        (None, None) => {
            if pos_len > 2 {
                bail!("too many positional arguments. Usage: dubu run [MODEL] \"<prompt>\"");
            }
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
                    bail!(
                        "missing prompt. Try:\n  dubu run \"Hello!\"\n  dubu run -i\n  dubu-kimchi"
                    );
                }
                trimmed
            } else {
                bail!(
                    "missing prompt. Try:\n  dubu run \"Hello!\"\n  dubu run <model> \"Hello!\"\n  dubu run -i\n  dubu-kimchi"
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

#[cfg(feature = "cluster")]
pub fn run_appliance_init(
    args: ApplianceInitArgs,
    config: Option<&Path>,
    sets: &[String],
    json: bool,
) -> Result<()> {
    let hub_cfg = crate::cmd::info::profile_config(config, sets)?.hub;
    let hub = HubConfig::from_env(
        Some(&hub_cfg.repo),
        Some(&hub_cfg.revision),
        Some(&hub_cfg.endpoint),
        None,
    )?;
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
    crate::onboarding::complete(&report.config_path)?;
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
            "disabled"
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

pub fn run_init(
    args: InitArgs,
    backend_arg: &str,
    json: bool,
    quiet: bool,
    config: Option<PathBuf>,
    sets: &[String],
) -> Result<()> {
    let hub_cfg = crate::cmd::info::profile_config(config.as_deref(), sets)?.hub;
    let hub = HubConfig::from_env(
        Some(&hub_cfg.repo),
        Some(&hub_cfg.revision),
        Some(&hub_cfg.endpoint),
        None,
    )?;
    let mut paths = Paths::resolve();
    if let Some(p) = config {
        paths.config_path = p;
    }
    let topo = MemoryTopology::detect();
    let budget = MemoryBudget::for_topology(&topo);
    let alloc_gib = budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = topo.total_reported_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let (adapter_name, backend_name, stack) = probe_stack_best_effort(backend_arg, &topo);
    let allow_auto = !args.no_auto_deps && stack.runtime.auto_deps;
    dubu_npu::npu::set_auto_deps_enabled(allow_auto);
    let npu_fix = if args.setup_npu {
        match dubu_npu::npu::apply_npu_fixes(&dubu_npu::npu::NpuFixOptions::default()) {
            Ok(rep) => Some(rep),
            Err(err) => {
                if !quiet && !json {
                    eprintln!("Warning: NPU runtime setup failed (GPU remains active): {err}");
                }
                None
            }
        }
    } else {
        None
    };
    let auto_deps = if !args.setup_npu && allow_auto {
        Some(dubu_npu::npu::ensure_stack_runtime_deps_auto(
            stack.npu.preferred_vendor,
        ))
    } else {
        None
    };
    let npu_deps = dubu_npu::npu::check_npu_dependencies();
    let mut catalog = discover_catalog(&paths, None, &hub).entries;
    catalog.push(dubu_catalog::catalog::hub::built_in_starter_entry());
    let rec = recommend_model(alloc_gib, &catalog);

    let selected_spec_str = args.model.clone().unwrap_or_else(|| rec.starter.clone());
    let should_pull = args.pull;

    let mut pulled = None;
    let mut default_model = selected_spec_str.clone();
    if should_pull {
        let spec = ModelSpec::parse(&selected_spec_str)?;
        let outcome = pull_model(
            &spec,
            &hub,
            &paths,
            &PullOptions {
                quiet: quiet || json,
                ..PullOptions::default()
            },
        )?;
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

    crate::onboarding::complete(&paths.config_path)?;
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
            "npu_fix": npu_fix,
            "auto_deps": auto_deps,
            "recommendation": rec,
            "pulled": pulled,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    if quiet {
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
    if let Some(ref auto) = auto_deps {
        for act in &auto.installed {
            println!(
                "  Auto deps     : [{}] {}/{}",
                act.status, act.vendor, act.artifact
            );
        }
    }
    println!(
        "  NPU deps      : {}",
        if npu_deps.ready {
            format!("{} ready", npu_deps.detected_npus)
        } else {
            "none active (GPU fallback)".to_owned()
        }
    );
    for check in &npu_deps.checks {
        if !matches!(check.status, dubu_npu::npu::DepStatus::Ok) {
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

pub(crate) fn probe_stack_best_effort(
    backend_arg: &str,
    topo: &MemoryTopology,
) -> (String, String, DubuConfig) {
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let npu = dubu_npu::npu::probe_npu();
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

pub fn run_pull(
    args: PullArgs,
    config: Option<PathBuf>,
    sets: &[String],
    catalog_dir: Option<PathBuf>,
    json: bool,
    quiet: bool,
) -> Result<()> {
    let mut paths = Paths::resolve();
    if let Some(ref p) = config {
        paths.config_path = p.clone();
    }
    let hub_cfg = crate::cmd::info::profile_config(config.as_deref(), sets)?.hub;
    let hub = HubConfig::from_env(
        Some(&hub_cfg.repo),
        Some(&hub_cfg.revision),
        Some(&hub_cfg.endpoint),
        None,
    )?;
    let spec = ModelSpec::parse(&args.model)?;
    let outcome = pull_model(
        &spec,
        &hub,
        &paths,
        &PullOptions {
            id_override: args.id,
            quant: args.quant,
            catalog_dir,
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
        "  dubu run {} \"The capital of France is\" -n 16",
        outcome.id
    );
    Ok(())
}

pub async fn run_models(
    top_filters: ModelMatrixFilters,
    action: Option<ModelsAction>,
    backend_arg: &str,
    url_override: Option<&str>,
    catalog_dir: Option<&Path>,
    config_path: Option<&Path>,
    sets: &[String],
    json: bool,
    quiet: bool,
) -> Result<()> {
    let paths = Paths::resolve();
    match action.unwrap_or(ModelsAction::List {
        filters: top_filters,
    }) {
        ModelsAction::Pull(args) => {
            let config_owned = config_path.map(Path::to_path_buf);
            let sets_owned = sets.to_vec();
            let catalog_dir_owned = catalog_dir.map(Path::to_path_buf);
            tokio::task::spawn_blocking(move || {
                run_pull(
                    args,
                    config_owned,
                    &sets_owned,
                    catalog_dir_owned,
                    json,
                    quiet,
                )
            })
            .await?
        }
        ModelsAction::List { filters } => {
            use crate::cmd::models_matrix::{
                MatrixFilter, ModelMatrixRow, ModelVariant, build_llm_rows, build_media_rows,
                format_tiers,
            };

            let show_catalog = filters.all
                || filters.uncensored
                || filters.standard
                || filters.fit
                || filters.tier.is_some()
                || filters.modality.is_some()
                || !filters.installed && !filters.media;
            let matrix_filter = MatrixFilter {
                uncensored: filters.uncensored,
                standard: filters.standard,
                fit_only: filters.fit,
                media: filters.media,
                installed: filters.installed,
                tier: filters.tier,
                modality: filters.modality,
                include_catalog: show_catalog,
            };

            let mut rows: Vec<ModelMatrixRow> = Vec::new();
            let mut reg = ModelRegistry::default();
            if !filters.media {
                reg = ModelRegistry::load(&paths.registry_path)?;
                let hw = fit::probe_hardware_snapshot(backend_arg);
                let live_status = match configured_client(url_override, config_path, sets) {
                    Ok((_, client)) => client.fetch_status().await,
                    Err(err) => {
                        crate::server_client::LiveServerStatus::offline("", Some(err.to_string()))
                    }
                };
                let entries = if show_catalog {
                    fit::discover_entries(config_path, catalog_dir).await?
                } else {
                    Vec::new()
                };
                let assessments =
                    fit::assess_catalog_entries(&hw, &entries, &live_status.models, false);
                rows.extend(build_llm_rows(&assessments, catalog_dir));
            }
            if filters.media || filters.all {
                let lock_path = catalog_dir
                    .map(|d| d.join("media/models.json"))
                    .filter(|p| p.is_file())
                    .unwrap_or_else(|| {
                        PathBuf::from(dubu_core::core::media_lock::DEFAULT_LOCK_PATH)
                    });
                rows.extend(build_media_rows(&lock_path));
            }
            rows.retain(|r| matrix_filter.matches(r));

            if json {
                if filters.installed
                    && !filters.all
                    && !filters.media
                    && !filters.uncensored
                    && !filters.fit
                {
                    println!("{}", serde_json::to_string_pretty(&reg)?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                }
                return Ok(());
            }
            if rows.is_empty() {
                println!("No models match the selected filters.");
                println!("Try:");
                println!("  dubu models --fit");
                println!("  dubu models --uncensored");
                println!("  dubu models --media");
                println!("  dubu pull {DEFAULT_STARTER_MODEL}");
                return Ok(());
            }
            let cols = [
                TableColumn::new("MODEL", |m: &ModelMatrixRow| {
                    if m.recommended {
                        format!("{} *", m.id)
                    } else {
                        m.id.clone()
                    }
                }),
                TableColumn::new("TYPE", |m: &ModelMatrixRow| match m.variant {
                    ModelVariant::Standard => output::dim(m.variant.label()),
                    ModelVariant::Uncensored => {
                        output::status_badge(BadgeLevel::Warn, m.variant.label())
                    }
                    ModelVariant::Media => output::cyan(m.variant.label()),
                }),
                TableColumn::new("TIERS", |m: &ModelMatrixRow| format_tiers(&m.tiers)),
                TableColumn::new("FIT", |m: &ModelMatrixRow| {
                    if m.variant == ModelVariant::Media {
                        output::cyan("MEDIA")
                    } else {
                        match &m.fit_verdict {
                            FitVerdict::FitsInUma => output::status_badge(BadgeLevel::Ok, "UMA"),
                            FitVerdict::StreamsFromSsd { .. } => {
                                output::status_badge(BadgeLevel::Warn, "SSD")
                            }
                            FitVerdict::DoesNotFit { .. } => {
                                output::status_badge(BadgeLevel::Error, "TOO BIG")
                            }
                        }
                    }
                }),
                TableColumn::new("STATUS", |m: &ModelMatrixRow| match m.status.as_str() {
                    "loaded" => output::status_badge(BadgeLevel::Ok, "loaded"),
                    "installed" => output::green("installed"),
                    _ => output::dim("hub"),
                }),
                TableColumn::new("HINT", |m: &ModelMatrixRow| m.hint.clone()),
            ];
            print!(
                "{}",
                output::render_table(&rows, &cols, output::terminal_width())
            );
            Ok(())
        }
        ModelsAction::Fit { limit } => {
            let hw = fit::probe_hardware_snapshot(backend_arg);
            let entries = fit::discover_entries(config_path, catalog_dir).await?;
            let mut rows = fit::assess_catalog_entries(&hw, &entries, &[], true);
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
        ModelsAction::Show { id, path } => {
            if path {
                let reg = ModelRegistry::load(&paths.registry_path)?;
                let resolved = reg.resolve_path(&id).with_context(|| {
                    format!("model '{id}' is not installed (run `dubu pull {id}`)")
                })?;
                println!("{}", resolved.display());
                return Ok(());
            }
            let hw = fit::probe_hardware_snapshot(backend_arg);
            let live_status = match configured_client(url_override, config_path, sets) {
                Ok((_, client)) => client.fetch_status().await,
                Err(err) => {
                    crate::server_client::LiveServerStatus::offline("", Some(err.to_string()))
                }
            };
            let entries = fit::discover_entries(config_path, catalog_dir).await?;
            let assessments =
                fit::assess_catalog_entries(&hw, &entries, &live_status.models, false);
            let item = assessments
                .into_iter()
                .find(|m| m.id.eq_ignore_ascii_case(&id))
                .with_context(|| {
                    format!(
                        "unknown model '{id}' (try `dubu models fit` or `dubu models list --all`)"
                    )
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
        ModelsAction::Rm { id, keep_files } => {
            let mut reg = ModelRegistry::load(&paths.registry_path)?;
            let removed = reg
                .remove(&id, !keep_files)?
                .with_context(|| format!("model '{id}' is not installed"))?;
            reg.save(&paths.registry_path)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "removed": removed.id,
                        "files_deleted": !keep_files,
                    }))?
                );
            } else {
                println!(
                    "Removed '{}' ({})",
                    removed.id,
                    if keep_files {
                        "registry entry only"
                    } else {
                        "registry entry and files deleted"
                    }
                );
            }
            Ok(())
        }
        ModelsAction::Verify {
            root,
            media_root,
            lock,
            models,
            modality,
        } => {
            if let Some(mroot) = media_root {
                #[cfg(all(feature = "serve", feature = "media"))]
                {
                    let lock_data = dubu_core::core::media_lock::load_lock(&lock)?;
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
                    let report = dubu_server::media::verify_model_root(&mroot, &lock_data, filter)?;
                    if json {
                        println!("{}", serde_json::to_string_pretty(&report)?);
                    } else if report.ok {
                        println!(
                            "{} Media models verified ({})",
                            output::status_badge(BadgeLevel::Ok, "OK"),
                            mroot.display()
                        );
                    } else {
                        println!(
                            "{} {} media artifact verification failure(s) under {}",
                            output::status_badge(BadgeLevel::Error, "FAIL"),
                            report.failure_count,
                            mroot.display()
                        );
                    }
                    if !report.ok {
                        bail!(
                            "{} media artifact verification failures",
                            report.failure_count
                        );
                    }
                }
                #[cfg(all(feature = "serve", feature = "media"))]
                return Ok(());
                #[cfg(not(all(feature = "serve", feature = "media")))]
                {
                    let _ = (mroot, lock, models, modality);
                    bail!(
                        "media root verification requires Cargo features `serve,media`; rebuild with --features serve,media"
                    );
                }
            }
            let report = dubu_catalog::catalog::verify_catalog(&root)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.ok {
                println!(
                    "{} Catalog verified ({} model(s), {} profile(s))",
                    output::status_badge(BadgeLevel::Ok, "OK"),
                    report.models_checked,
                    report.profiles_checked
                );
            } else {
                println!(
                    "{} Catalog verification failed ({} error(s))",
                    output::status_badge(BadgeLevel::Error, "FAIL"),
                    report.errors.len()
                );
                for err in &report.errors {
                    println!("  - {err}");
                }
            }
            if !report.ok {
                bail!("catalog verification failed: {}", report.errors.join("; "));
            }
            Ok(())
        }
        ModelsAction::Build { output, root } => {
            dubu_catalog::catalog::hub::bundle::publish_files(&root, &output)
        }
        ModelsAction::Resolve {
            pipeline,
            registry,
            adapter,
            install,
        } => {
            tokio::task::spawn_blocking(move || -> Result<()> {
                use dubu_catalog::catalog::hub::bundle::Registry;
                let bundle = match registry {
                    Some(path) => Registry::open(&path)?,
                    None => Registry::fetch(&dubu_catalog::catalog::HubConfig::from_env(
                        None, None, None, None,
                    )?)?,
                };
                let lock = bundle.resolve(&pipeline, adapter.as_slice())?;
                if let Some(home) = install {
                    println!("{}", lock.install(&home)?.display());
                } else {
                    println!("{}", serde_json::to_string_pretty(&lock)?);
                }
                Ok(())
            })
            .await?
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cluster")]
    use crate::args::ClusterAction;
    use crate::args::{Cli, Commands};
    use clap::Parser;

    #[test]
    fn canonical_setup_commands_parse_without_aliases() -> Result<()> {
        #[cfg(feature = "cluster")]
        {
            let a = Cli::try_parse_from([
                "dubu",
                "cluster",
                "init",
                "--no-tls",
                "--no-self-signed-tls",
            ])?;
            assert!(matches!(
                a.command,
                Some(Commands::Cluster {
                    action: ClusterAction::Init(ApplianceInitArgs {
                        no_tls: true,
                        no_self_signed_tls: true,
                        ..
                    })
                })
            ));
        }
        assert!(Cli::try_parse_from(["dubu", "setup"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "start"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "up"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "status"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "tui"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "catalog", "list"]).is_err());
        assert!(Cli::try_parse_from(["dubu", "init", "--mode", "appliance"]).is_err());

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
                }),
                ..
            })
        ));
        let fit = Cli::try_parse_from(["dubu", "models", "fit", "--limit", "5"])?;
        assert!(matches!(
            fit.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Fit { limit: 5 }),
                ..
            })
        ));
        let show = Cli::try_parse_from(["dubu", "models", "show", "qwen3-0.6b", "--path"])?;
        assert!(matches!(
            show.command,
            Some(Commands::Models {
                action: Some(ModelsAction::Show { path: true, .. }),
                ..
            })
        ));
        let bare = Cli::try_parse_from(["dubu"])?;
        assert!(bare.command.is_none());
        let doc = Cli::try_parse_from(["dubu", "--json", "doctor"])?;
        assert!(doc.json && matches!(doc.command, Some(Commands::Doctor { .. })));
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_pull_does_not_panic_inside_tokio_runtime() {
        let missing = std::env::temp_dir().join("dubu-nonexistent-model-fixture.gguf");
        let pull_args = PullArgs {
            model: missing.to_string_lossy().into_owned(),
            id: None,
            quant: None,
            from_hub: false,
        };
        let res =
            tokio::task::spawn_blocking(move || run_pull(pull_args, None, &[], None, false, true))
                .await
                .unwrap();
        assert!(res.is_err());
    }
}
