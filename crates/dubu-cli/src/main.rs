//! Command-line interface and interactive TUI for the DUBU inference stack.

mod args;
mod chat_cmd;
mod eval;
mod fit;
mod info_cmd;
mod output;
mod run_cmd;
mod serve_cmd;
mod server_client;
mod setup_cmd;
mod tui;

use std::io::IsTerminal;

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, Parser};
use dubu_kernels::{BackendPreference, Device};
use dubu_kv::KvDType;
use dubu_server::ServerDefaults;

use args::{
    BenchAction, CatalogAction, Cli, ClusterAction, Commands, ConfigAction, HardwareSuiteArg,
    SnapshotKindArg,
};
pub(crate) use args::{DistArgs, SsdOffloadArgs};
pub(crate) use info_cmd::resolve_stack_config;
pub(crate) use run_cmd::run_if_worker_rank;

pub(crate) fn parse_kv_dtype(s: &str) -> Result<KvDType> {
    Ok(KvDType::parse(s)?)
}

pub(crate) fn resolve_quantize_tp(
    tp: Option<usize>,
    parsed_size: Option<(f64, Option<usize>)>,
) -> usize {
    if let Some(t) = tp {
        return t;
    }
    match parsed_size {
        Some((_, Some(nodes))) => nodes,
        Some((_, None)) => 1,
        None => 2,
    }
}

fn init_device(backend: &str) -> Result<Device> {
    let pref = BackendPreference::parse(backend)?;
    Device::init(pref).context("failed to initialize CubeCL UMA device")
}

fn main() {
    // Windows defaults the main thread to a 1 MiB stack, which clap's unoptimized
    // debug Command builder can overflow; run on an 8 MiB stack matching Linux.
    let handle = std::thread::Builder::new()
        .name("dubu-main".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(8 * 1024 * 1024)
                .build()
                .map_err(|e| (e.into(), false))?;
            rt.block_on(async_main())
        });
    let outcome = match handle {
        Ok(h) => h
            .join()
            .unwrap_or_else(|_| Err((anyhow::anyhow!("dubu main thread panicked"), false))),
        Err(err) => Err((err.into(), false)),
    };
    if let Err((err, wants_json)) = outcome {
        if wants_json {
            eprintln!("{}", output::render_json_error(&err, "command_failed"));
        } else {
            eprintln!("Error: {err:#}");
        }
        std::process::exit(1);
    }
}

async fn async_main() -> std::result::Result<(), (anyhow::Error, bool)> {
    let cli = Cli::parse();
    let is_tui = matches!(cli.command, Some(Commands::Tui { .. }))
        || (cli.command.is_none()
            && std::io::stdin().is_terminal()
            && std::io::stdout().is_terminal());
    if !is_tui {
        let default_filter = if cli.verbose {
            "debug"
        } else if cli.quiet {
            "error"
        } else {
            "warn"
        };
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_filter));
        tracing_subscriber::fmt().with_env_filter(env_filter).init();
    }

    let wants_json = cli.json;
    dispatch(cli).await.map_err(|err| (err, wants_json))
}

async fn dispatch(cli: Cli) -> Result<()> {
    let backend_pref =
        info_cmd::peek_backend_preference(cli.config.as_deref(), &cli.sets, cli.backend.as_deref());
    let Some(command) = cli.command else {
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            return tui::run_tui(
                None,
                None,
                None,
                &backend_pref,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )
            .await;
        }
        Cli::command().print_help()?;
        println!();
        return Ok(());
    };

    match command {
        Commands::Tui {
            url,
            catalog_dir,
            hf_repo,
        } => {
            tui::run_tui(
                url,
                catalog_dir,
                hf_repo,
                &backend_pref,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )
            .await
        }
        Commands::Init(args) => {
            let json = cli.json;
            let quiet = cli.quiet;
            let backend = backend_pref.clone();
            tokio::task::spawn_blocking(move || setup_cmd::run_init(args, &backend, json, quiet))
                .await?
        }
        Commands::Pull(args) => {
            let json = cli.json;
            let quiet = cli.quiet;
            tokio::task::spawn_blocking(move || setup_cmd::run_pull(args, json, quiet)).await?
        }
        Commands::Run {
            args,
            model,
            prompt,
            max_tokens,
            temperature,
            ctx,
            kv_dtype,
            no_repack,
            lora,
            engram,
        } => {
            let (model, prompt) = setup_cmd::resolve_run_target(model, prompt, args)?;
            let dev = init_device(&backend_pref)?;
            let (mut stack, _, _) = resolve_stack_config(
                &dev,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(
                kv_dtype.as_deref(),
                &stack.engine.kv_dtype,
                dev.profile.prefer_q8_kv,
            )?;
            let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
            run_cmd::cmd_run(
                dev,
                model,
                &prompt,
                max_tokens,
                temperature,
                &stack,
                kv_dt,
                !no_repack,
                stack.engine.speculative.clone(),
                dist_cfg,
                lora.parse_specs()?,
                engram.to_spec()?,
            )
        }
        Commands::Chat(args) => chat_cmd::run_chat(args).await,
        Commands::Serve {
            model,
            catalog,
            model_id,
            host,
            port,
            ctx,
            kv_dtype,
            no_repack,
            lazy,
            media,
            lora,
            engram,
        } => {
            let dev = init_device(&backend_pref)?;
            let (mut stack, _, npu_probe) = resolve_stack_config(
                &dev,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
            )?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(ref h) = host {
                stack.server.host = h.clone();
            }
            if let Some(p) = port {
                stack.server.port = p;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(
                kv_dtype.as_deref(),
                &stack.engine.kv_dtype,
                dev.profile.prefer_q8_kv,
            )?;
            let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
            let server_defaults = ServerDefaults {
                speculative: stack.engine.speculative.clone(),
                live_model: stack.runtime.live_model.clone(),
                tts_url: stack.media.tts_url.clone(),
                stt_url: stack.media.stt_url.clone(),
                ..ServerDefaults::default()
            };
            let bind_host = stack.server.host.clone();
            let bind_port = stack.server.port;
            serve_cmd::cmd_serve(
                dev,
                stack,
                npu_probe,
                model,
                catalog,
                model_id,
                bind_host,
                bind_port,
                kv_dt,
                !no_repack,
                lazy,
                media,
                lora.parse_specs()?,
                engram.to_spec()?,
                server_defaults,
                dist_cfg,
            )
            .await
        }
        Commands::Quantize {
            input,
            imatrix,
            tp,
            recipe,
            size,
            output_dir,
            threads,
            analyze,
            budget_gb,
            workload,
            ctx,
            batch,
            d_over_n,
            block_ldlq,
            e2e_qp,
            lora,
        } => {
            let parsed_size = size
                .as_deref()
                .map(dubu_core::parse_size_spec_gib)
                .transpose()?;
            let eff_tp = resolve_quantize_tp(tp, parsed_size);
            let eff_budget_gb = budget_gb.or_else(|| parsed_size.map(|(gib, _)| gib));
            let eff_recipe = recipe.unwrap_or_else(|| "budget".to_owned());
            dubu_quant::run_quantize(dubu_quant::QuantizeOptions {
                input,
                imatrix,
                tp: eff_tp,
                recipe: eff_recipe,
                output_dir,
                threads,
                analyze,
                budget_gb: eff_budget_gb,
                workload,
                ctx,
                batch,
                d_over_n,
                block_ldlq,
                e2e_qp,
                lora,
            })
        }
        Commands::Models { action } => {
            setup_cmd::run_models(action, &backend_pref, cli.json, cli.quiet).await
        }
        Commands::Bench { action } => {
            dispatch_bench(
                *action,
                &backend_pref,
                cli.config.as_deref(),
                &cli.sets,
                cli.backend.as_deref(),
                cli.json,
            )
            .await
        }
        Commands::Status { url } => {
            setup_cmd::run_status(url.as_deref(), cli.json, &backend_pref).await
        }
        Commands::Config { action } => match action.unwrap_or(ConfigAction::Show) {
            ConfigAction::Show => {
                let dev = init_device(&backend_pref)?;
                let (stack, prov, _) = resolve_stack_config(
                    &dev,
                    cli.config.as_deref(),
                    &cli.sets,
                    cli.backend.as_deref(),
                )?;
                info_cmd::cmd_config_show(&dev, &stack, &prov, cli.json)
            }
            ConfigAction::Keys => info_cmd::cmd_config_keys(cli.json),
            ConfigAction::Set { pairs } => {
                info_cmd::cmd_config_set(cli.config.as_deref(), &pairs, cli.json)
            }
            ConfigAction::Validate { path } => {
                info_cmd::cmd_config_validate(path.as_deref().or(cli.config.as_deref()), cli.json)
            }
            ConfigAction::Completions { shell } => {
                let mut cmd = Cli::command();
                clap_complete::generate(shell, &mut cmd, "dubu", &mut std::io::stdout());
                Ok(())
            }
        },
        Commands::Doctor {
            fix,
            percent,
            reset,
            render_device,
            usb4_addr,
            topology,
        } => {
            let dev = BackendPreference::parse(&backend_pref)
                .and_then(Device::init)
                .ok();
            let npu = dubu_npu::probe_npu();
            info_cmd::cmd_doctor(
                dev.as_ref(),
                Some(&npu),
                fix,
                percent,
                reset,
                &render_device,
                usb4_addr.as_deref(),
                topology.as_deref(),
                cli.json,
            )
        }
        Commands::Cluster { action } => match action {
            ClusterAction::Worker {
                model,
                ctx,
                kv_dtype,
                no_repack,
            } => {
                let dev = init_device(&backend_pref)?;
                let (mut stack, _, _) = resolve_stack_config(
                    &dev,
                    cli.config.as_deref(),
                    &cli.sets,
                    cli.backend.as_deref(),
                )?;
                if let Some(c) = ctx {
                    stack.engine.ctx = c;
                }
                stack.validate()?;
                let kv_dt = info_cmd::resolve_kv_dtype(
                    kv_dtype.as_deref(),
                    &stack.engine.kv_dtype,
                    dev.profile.prefer_q8_kv,
                )?;
                let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
                serve_cmd::cmd_worker(dev, model, &stack, kv_dt, !no_repack, dist_cfg)
            }
            ClusterAction::Appliance {
                dubu_bin,
                pingap_bin,
            } => {
                let dev = BackendPreference::parse(&backend_pref)
                    .and_then(Device::init)
                    .ok();
                let stack = if let Some(ref d) = dev {
                    resolve_stack_config(
                        d,
                        cli.config.as_deref(),
                        &cli.sets,
                        cli.backend.as_deref(),
                    )?
                    .0
                } else {
                    let mut cfg = dubu_core::DubuConfig::default();
                    let default_cfg = dubu_catalog::Paths::resolve().config_path;
                    let cfg_file = cli
                        .config
                        .as_deref()
                        .or_else(|| default_cfg.is_file().then_some(default_cfg.as_path()));
                    if let Some(p) = cfg_file {
                        cfg.merge_partial(dubu_core::DubuConfig::load_toml_patch(p)?, None);
                    }
                    cfg.apply_env()?;
                    for expr in &cli.sets {
                        cfg.apply_set(expr, None)?;
                    }
                    cfg.validate()?;
                    cfg
                };
                let self_bin = dubu_bin
                    .or_else(|| std::env::current_exe().ok())
                    .context("resolve dubu binary path")?;
                dubu_server::run_appliance(&stack, &self_bin, &pingap_bin).await
            }
            ClusterAction::Compose { dir, args } => dubu_server::run_compose(&dir, &args),
        },
        Commands::Catalog { action } => {
            let json = cli.json;
            tokio::task::spawn_blocking(move || run_catalog_action(action, json)).await?
        }
    }
}

async fn dispatch_bench(
    action: BenchAction,
    backend_pref: &str,
    config_path: Option<&std::path::Path>,
    sets: &[String],
    backend_override: Option<&str>,
    json: bool,
) -> Result<()> {
    match action {
        BenchAction::Run(args) => {
            eval::cmd_run_eval(*args, backend_pref, config_path, sets, backend_override)
        }
        BenchAction::Layers(args) => {
            eval::cmd_layers(*args, backend_pref, config_path, sets, backend_override)
        }
        BenchAction::Sim { seed } => dubu_bench::micro::run_sim_ablations(seed, json).map(|_| ()),
        BenchAction::Hardware {
            suite,
            iters,
            save_calibration,
            dist,
        } => {
            if matches!(suite, HardwareSuiteArg::Rdma) {
                return dubu_bench::micro::run_rdma_bench(iters, dist.to_config()?);
            }
            let dev = init_device(backend_pref)?;
            let (stack, _, npu_probe) =
                resolve_stack_config(&dev, config_path, sets, backend_override)?;
            let all = matches!(suite, HardwareSuiteArg::All);
            dubu_bench::micro::run_hardware_bench(
                &dev,
                &stack,
                &npu_probe,
                &dubu_bench::micro::HardwareBenchRequest {
                    synthetic: all || matches!(suite, HardwareSuiteArg::Synthetic),
                    run_npu: all || matches!(suite, HardwareSuiteArg::Npu),
                    quant_lab: all || matches!(suite, HardwareSuiteArg::QuantLab),
                    save_calibration,
                    iters,
                },
            )?;
            if all {
                dubu_bench::micro::run_rdma_bench(iters, dist.to_config()?)?;
            }
            Ok(())
        }
        BenchAction::Lora {
            model,
            lora,
            modes,
            ctx,
            kv_dtype,
            lora_dtype,
            scale,
            check_drift,
            ssd_offload,
        } => {
            let dev = init_device(backend_pref)?;
            let kv_dt = parse_kv_dtype(&kv_dtype)?;
            dubu_bench::micro::run_lora_bench(
                dev,
                &dubu_bench::micro::LoraBenchRequest {
                    model,
                    lora,
                    modes,
                    ctx,
                    kv_dtype: kv_dt,
                    lora_dtype,
                    scale,
                    check_drift,
                    ssd_offload,
                },
            )
        }
        BenchAction::SynthLora {
            model,
            output,
            rank,
            alpha,
            preset,
            dtype,
            scale,
            seed,
            format,
        } => dubu_bench::micro::generate_synthetic_lora(&dubu_bench::micro::SynthLoraRequest {
            model,
            output,
            rank,
            alpha,
            preset,
            dtype,
            scale,
            seed,
            format,
        }),
        BenchAction::Snapshot {
            kind,
            model,
            label,
            layers,
            load_layers,
            prompt,
            ctx,
            kv_dtype,
            no_repack,
            corpora,
            chunks,
            chunk_size,
            stride,
            mode,
            topk,
            skip_model_hash,
            output,
            max_batch,
            moe_spec_expert_budget,
            ssd,
            dist,
            engram,
        } => {
            let dev = init_device(backend_pref)?;
            match kind {
                SnapshotKindArg::Logits => eval::cmd_snapshot_logits(
                    dev,
                    eval::SnapshotLogitsArgs {
                        model,
                        label,
                        ctx,
                        kv_dtype,
                        no_repack,
                        corpora,
                        chunks,
                        chunk_size,
                        stride,
                        mode,
                        topk,
                        skip_model_hash,
                        output,
                        max_batch,
                        moe_spec_expert_budget,
                        ssd,
                        dist,
                        engram,
                    },
                    config_path,
                    sets,
                    backend_override,
                ),
                SnapshotKindArg::Acts => eval::cmd_snapshot_acts(
                    dev,
                    eval::SnapshotActsArgs {
                        model,
                        label,
                        layers,
                        load_layers,
                        prompt,
                        ctx,
                        kv_dtype,
                        no_repack,
                        skip_model_hash,
                        output,
                        max_batch,
                        moe_spec_expert_budget,
                        ssd,
                        dist,
                    },
                    config_path,
                    sets,
                    backend_override,
                ),
            }
        }
        BenchAction::Compare(args) => eval::cmd_compare(args),
        BenchAction::Frontier(args) => eval::cmd_frontier(args),
        BenchAction::Ingest(args) => eval::cmd_ingest(args),
    }
}

fn run_catalog_action(action: CatalogAction, json: bool) -> Result<()> {
    match action {
        CatalogAction::List {
            catalog_dir,
            media,
            modality,
        } => {
            if media {
                let lock_data =
                    dubu_media::load_lock(std::path::Path::new(dubu_media::DEFAULT_LOCK_PATH))?;
                let mut items: Vec<_> = lock_data
                    .models
                    .iter()
                    .filter(|(_, entry)| {
                        modality
                            .as_deref()
                            .is_none_or(|m| entry.modality_str() == m)
                    })
                    .map(|(id, entry)| {
                        serde_json::json!({
                            "id": id,
                            "modality": entry.modality_str(),
                            "license": entry.license,
                            "files": entry.files.len(),
                            "loras": entry.loras.len(),
                        })
                    })
                    .collect();
                items.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
                println!("{}", serde_json::to_string_pretty(&items)?);
                return Ok(());
            }
            let paths = dubu_catalog::Paths::resolve();
            let hub = dubu_catalog::resolve_selected_hub(&paths, None, None)?;
            let snapshot =
                dubu_catalog::load_selected_catalog_local(&paths, catalog_dir.as_deref(), &hub);
            let mut entries = snapshot.entries;
            if entries.is_empty() {
                entries.push(dubu_catalog::hub::built_in_starter_entry());
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
                return Ok(());
            }
            let cols = [
                output::TableColumn::new("MODEL ID", |e: &dubu_catalog::CatalogModelEntry| {
                    e.id.clone()
                }),
                output::TableColumn::new("KIND", |e: &dubu_catalog::CatalogModelEntry| {
                    e.kind.clone()
                }),
                output::TableColumn::new("EST. SIZE", |e: &dubu_catalog::CatalogModelEntry| {
                    e.approx_gib
                        .map(|g| format!("{g:.1} GiB"))
                        .unwrap_or_else(|| "—".to_owned())
                }),
                output::TableColumn::new("SOURCE", |e: &dubu_catalog::CatalogModelEntry| {
                    e.files
                        .first()
                        .and_then(|f| f.repo.as_deref())
                        .unwrap_or(dubu_catalog::DEFAULT_HF_REPO)
                        .to_owned()
                }),
            ];
            print!(
                "{}",
                output::render_table(&entries, &cols, output::terminal_width())
            );
            Ok(())
        }
        CatalogAction::Build { output, root } => {
            dubu_catalog::hub::bundle::publish_files(&root, &output)
        }
        CatalogAction::Resolve {
            pipeline,
            registry,
            adapter,
            install,
        } => {
            use dubu_catalog::hub::bundle::Registry;
            let bundle = match registry {
                Some(path) => Registry::open(&path)?,
                None => {
                    Registry::fetch(&dubu_catalog::HubConfig::from_env(None, None, None, None)?)?
                }
            };
            let lock = bundle.resolve(&pipeline, adapter.as_slice())?;
            if let Some(home) = install {
                println!("{}", lock.install(&home)?.display());
            } else {
                println!("{}", serde_json::to_string_pretty(&lock)?);
            }
            Ok(())
        }
        CatalogAction::Verify { root } => {
            let report = dubu_catalog::verify_catalog(&root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.ok {
                bail!("catalog verification failed: {}", report.errors.join("; "));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod launch_tests;
