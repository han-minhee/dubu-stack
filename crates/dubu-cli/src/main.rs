mod args;
mod chat_cmd;
mod eval;
mod fit;
mod info_cmd;
mod lora_cmd;
mod media;
mod ops;
mod output;
mod run_cmd;
mod serve_cmd;
mod server_client;
mod setup_cmd;
mod tui;

use std::io::IsTerminal;

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use dubu_dist::DistConfig;
use dubu_kernels::{BackendPreference, Device};
use dubu_kv::KvDType;
use dubu_server::ServerDefaults;

use args::{BenchAction, Cli, Commands};
pub(crate) use args::{DistArgs, SsdOffloadArgs};
pub(crate) use info_cmd::{cmd_info, resolve_stack_config};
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

fn command_wants_json(cmd: &Option<Commands>) -> bool {
    match cmd {
        Some(Commands::Status { json, .. })
        | Some(Commands::Info { json })
        | Some(Commands::Config { json }) => *json,
        Some(Commands::Doctor(args)) => args.json,
        Some(Commands::Init(args)) => args.json,
        Some(Commands::Pull(args)) => args.json,
        Some(Commands::Models { action }) => match action {
            Some(setup_cmd::ModelsAction::List { json, .. })
            | Some(setup_cmd::ModelsAction::Recommend { json, .. })
            | Some(setup_cmd::ModelsAction::Show { json, .. })
            | Some(setup_cmd::ModelsAction::Catalog { json, .. }) => *json,
            Some(setup_cmd::ModelsAction::Pull(args)) => args.json,
            _ => false,
        },
        _ => false,
    }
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
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .init();
    }

    let wants_json = command_wants_json(&cli.command);
    dispatch(cli).await.map_err(|err| (err, wants_json))
}

async fn dispatch(cli: Cli) -> Result<()> {
    let Some(command) = cli.command else {
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            return tui::run_tui(None, None, None, &cli.backend, cli.config.as_deref()).await;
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
                &cli.backend,
                cli.config.as_deref(),
            )
            .await
        }
        Commands::Status { url, json } => {
            setup_cmd::run_status(url.as_deref(), json, &cli.backend).await
        }
        Commands::Chat(args) => chat_cmd::run_chat(args).await,
        Commands::Completion { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "dubu", &mut std::io::stdout());
            Ok(())
        }
        Commands::Info { json } => {
            let dev = init_device(&cli.backend)?;
            let (stack, npu) = resolve_stack_config(&dev, cli.config.as_deref())?;
            if json {
                info_cmd::cmd_info_json(&dev, &stack, &npu)
            } else {
                cmd_info(&dev, Some(&stack), Some(&npu))
            }
        }
        Commands::Config { json } => {
            let dev = init_device(&cli.backend)?;
            let (stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            info_cmd::cmd_config(&dev, &stack, json)
        }
        Commands::Run {
            args,
            model,
            prompt,
            max_tokens,
            temperature,
            ctx,
            max_batch,
            kv_dtype,
            no_repack,
            spec,
            dist,
            ssd,
            lora,
            npu,
        } => {
            let (model, prompt) = setup_cmd::resolve_run_target(model, prompt, args)?;
            let dev = init_device(&cli.backend)?;
            let (mut stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            ssd.apply_to(&mut stack.ssd)?;
            npu.apply_to(&mut stack.npu)?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(b) = max_batch {
                stack.engine.max_batch = b;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), dev.profile.prefer_q8_kv)?;
            run_cmd::cmd_run(
                dev,
                model,
                &prompt,
                max_tokens,
                temperature,
                &stack,
                kv_dt,
                !no_repack,
                spec.speculative_ngram,
                spec.speculative_mtp,
                spec.speculative_self_draft,
                spec.speculative_k,
                spec.moe_spec_expert_budget,
                dist.to_config()?,
                lora.parse_specs()?,
            )
        }
        Commands::Bench { action } => match *action {
            BenchAction::Rdma { iters, dist } => {
                dubu_bench::micro::run_rdma_bench(iters, dist.to_config()?)
            }
            BenchAction::Synthetic {
                iters,
                save_calibration,
            } => {
                let dev = init_device(&cli.backend)?;
                let (stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                cmd_info(&dev, Some(&stack), Some(&npu_probe))?;
                println!();
                dubu_bench::micro::run_hardware_bench(
                    &dev,
                    &stack,
                    &npu_probe,
                    &dubu_bench::micro::HardwareBenchRequest {
                        synthetic: true,
                        run_npu: false,
                        quant_lab: false,
                        save_calibration,
                        iters,
                    },
                )
            }
            BenchAction::Npu {
                iters,
                save_calibration,
                npu,
            } => {
                let dev = init_device(&cli.backend)?;
                let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                npu.apply_to(&mut stack.npu)?;
                stack.validate()?;
                cmd_info(&dev, Some(&stack), Some(&npu_probe))?;
                println!();
                dubu_bench::micro::run_hardware_bench(
                    &dev,
                    &stack,
                    &npu_probe,
                    &dubu_bench::micro::HardwareBenchRequest {
                        synthetic: false,
                        run_npu: true,
                        quant_lab: false,
                        save_calibration,
                        iters,
                    },
                )
            }
            BenchAction::QuantLab { iters } => {
                let dev = init_device(&cli.backend)?;
                let (stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                cmd_info(&dev, Some(&stack), Some(&npu_probe))?;
                println!();
                dubu_bench::micro::run_hardware_bench(
                    &dev,
                    &stack,
                    &npu_probe,
                    &dubu_bench::micro::HardwareBenchRequest {
                        synthetic: false,
                        run_npu: false,
                        quant_lab: true,
                        save_calibration: false,
                        iters,
                    },
                )
            }
            BenchAction::Model {
                model,
                profile,
                no_repack,
                iters: _,
                ctx,
                max_batch,
                kv_dtype,
                batch_decode,
                prompt_len,
                gen_len,
                spec,
                dist,
                ssd,
                lora,
                npu,
            } => {
                let dev = init_device(&cli.backend)?;
                let model = setup_cmd::resolve_model_input(&model);
                let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                ssd.apply_to(&mut stack.ssd)?;
                npu.apply_to(&mut stack.npu)?;
                if let Some(c) = ctx {
                    stack.engine.ctx = c;
                }
                if let Some(b) = max_batch {
                    stack.engine.max_batch = b;
                }
                stack.validate()?;
                let kv_dt =
                    info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), dev.profile.prefer_q8_kv)?;
                cmd_info(&dev, Some(&stack), Some(&npu_probe))?;
                println!();
                let speculative = dubu_engine::SpeculativeConfig {
                    strategy: if spec.speculative_mtp {
                        dubu_engine::DraftStrategyKind::Mtp
                    } else if spec.speculative_ngram {
                        dubu_engine::DraftStrategyKind::Ngram
                    } else if spec.speculative_self_draft {
                        dubu_engine::DraftStrategyKind::SelfDraft
                    } else {
                        dubu_engine::DraftStrategyKind::Off
                    },
                    k: spec.speculative_k,
                    expert_budget: spec.moe_spec_expert_budget,
                };
                dubu_bench::micro::run_model_bench(
                    dev,
                    &dubu_bench::micro::ModelBenchRequest {
                        model_path: model,
                        repack_soa: !no_repack,
                        profile,
                        kv_dtype: kv_dt,
                        batch_decode,
                        prompt_len,
                        gen_len,
                        speculative,
                        dist_cfg: dist.to_config()?,
                        loras: lora.parse_specs()?,
                    },
                    &stack,
                )
            }
        },
        Commands::Repack { model } => {
            let dev = init_device(&cli.backend)?;
            run_cmd::cmd_repack(dev, model)
        }
        Commands::Serve {
            model,
            catalog,
            model_id,
            host,
            port,
            ctx,
            max_batch,
            kv_dtype,
            no_repack,
            lazy,
            spec,
            live_model,
            tts_url,
            stt_url,
            max_concurrent,
            max_loaded_models,
            request_timeout,
            dist,
            ssd,
            lora,
            npu,
        } => {
            let dev = init_device(&cli.backend)?;
            let live_model = live_model.or_else(|| {
                std::env::var("DUBU_LIVE_MODEL")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            });
            let tts_url = tts_url.or_else(|| std::env::var("DUBU_TTS_URL").ok());
            let stt_url = stt_url.or_else(|| std::env::var("DUBU_STT_URL").ok());
            let server_defaults = ServerDefaults {
                speculative: dubu_engine::SpeculativeConfig {
                    strategy: if spec.speculative_mtp {
                        dubu_engine::DraftStrategyKind::Mtp
                    } else if spec.speculative_ngram {
                        dubu_engine::DraftStrategyKind::Ngram
                    } else if spec.speculative_self_draft {
                        dubu_engine::DraftStrategyKind::SelfDraft
                    } else {
                        dubu_engine::DraftStrategyKind::Off
                    },
                    k: spec.speculative_k,
                    expert_budget: spec.moe_spec_expert_budget,
                },
                live_model,
                tts_url: tts_url.filter(|s| !s.trim().is_empty()),
                stt_url: stt_url.filter(|s| !s.trim().is_empty()),
                ..ServerDefaults::default()
            };
            let lora_specs = lora.parse_specs()?;
            let model = model.map(|m| setup_cmd::resolve_model_input(&m));
            let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
            let dist_cfg = dist.to_config()?;
            ssd.apply_to(&mut stack.ssd)?;
            npu.apply_to(&mut stack.npu)?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(b) = max_batch {
                stack.engine.max_batch = b;
            }
            if let Some(m) = max_concurrent {
                stack.server.max_concurrent_requests = m;
            }
            if let Some(m) = max_loaded_models {
                stack.server.max_loaded_models = m;
            }
            if let Some(t) = request_timeout {
                stack.server.request_timeout_secs = t;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), dev.profile.prefer_q8_kv)?;
            serve_cmd::cmd_serve(
                dev,
                stack,
                npu_probe,
                model,
                catalog,
                model_id,
                host,
                port,
                kv_dt,
                !no_repack,
                lazy,
                lora_specs,
                spec.moe_spec_expert_budget,
                server_defaults,
                dist_cfg,
            )
            .await
        }
        Commands::Worker {
            model,
            ctx,
            max_batch,
            kv_dtype,
            no_repack,
            dist,
            ssd,
            npu,
        } => {
            let dev = init_device(&cli.backend)?;
            let (mut stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            ssd.apply_to(&mut stack.ssd)?;
            npu.apply_to(&mut stack.npu)?;
            if let Some(c) = ctx {
                stack.engine.ctx = c;
            }
            if let Some(b) = max_batch {
                stack.engine.max_batch = b;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), dev.profile.prefer_q8_kv)?;
            serve_cmd::cmd_worker(dev, model, &stack, kv_dt, !no_repack, dist.to_config()?)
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
        Commands::Eval { action } => {
            eval::run_eval_command(*action, &cli.backend, cli.config.as_deref())
        }
        Commands::Media { action } => media::run_media_command(*action).await,
        Commands::Ops { action } => {
            // Hub resolution and installation use the blocking HTTP client.
            tokio::task::spawn_blocking(move || ops::run_ops_command(*action)).await?
        }
        Commands::Lora { action } => lora_cmd::run_lora_command(*action, &cli.backend),
        Commands::Init(args) => {
            let backend = cli.backend.clone();
            tokio::task::spawn_blocking(move || setup_cmd::run_init(args, &backend)).await?
        }
        Commands::Doctor(args) => setup_cmd::run_doctor(args, &cli.backend),
        Commands::Pull(args) => {
            tokio::task::spawn_blocking(move || setup_cmd::run_pull(args)).await?
        }
        Commands::Models { action } => setup_cmd::run_models(action, &cli.backend).await,
        Commands::Up(args) => {
            let up_args = args.clone();
            let prepared =
                tokio::task::spawn_blocking(move || setup_cmd::prepare_up(&up_args)).await??;
            let dev = init_device(&cli.backend)?;
            let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
            if let Some(c) = args.ctx {
                stack.engine.ctx = c;
            }
            if let Some(b) = args.max_batch {
                stack.engine.max_batch = b;
            }
            stack.validate()?;
            let kv_dt =
                info_cmd::resolve_kv_dtype(args.kv_dtype.as_deref(), dev.profile.prefer_q8_kv)?;
            let client_host = if prepared.host == "0.0.0.0" || prepared.host == "::" {
                "127.0.0.1"
            } else {
                prepared.host.as_str()
            };
            println!("{}", output::cyan(&output::bold("Starting Dubu server")));
            print!(
                "{}",
                output::render_fields(&[
                    ("Model", prepared.model_id.clone()),
                    ("File", prepared.model_path.display().to_string()),
                    ("Listen", format!("{}:{}", prepared.host, prepared.port)),
                    ("API", format!("http://{client_host}:{}/v1", prepared.port)),
                    ("Chat", "dubu chat".to_owned()),
                    ("Status", "dubu status".to_owned()),
                ])
            );
            let Some(state) = serve_cmd::build_local_server_state(
                dev,
                prepared.model_id,
                prepared.model_path,
                stack,
                npu_probe,
                kv_dt,
                !args.no_repack,
                args.lazy,
                Vec::new(),
                None,
                ServerDefaults::default(),
                &DistConfig::default(),
            )?
            else {
                return Ok(());
            };
            dubu_server::serve(state, &format!("{}:{}", prepared.host, prepared.port)).await
        }
    }
}

#[cfg(test)]
mod launch_tests;
