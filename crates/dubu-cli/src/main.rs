mod args;
mod bench_cmd;
mod eval;
mod info_cmd;
mod lora_cmd;
mod media;
mod npu_bench;
mod ops;
mod quant_lab;
mod quantize;
mod run_cmd;
mod serve_cmd;
mod setup_cmd;

use anyhow::{Context, Result};
use clap::Parser;
use dubu_dist::DistConfig;
use dubu_kernels::{BackendPreference, UmaDevice};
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

fn init_device(backend: &str) -> Result<UmaDevice> {
    let pref = BackendPreference::parse(backend)?;
    UmaDevice::init(pref).context("failed to initialize CubeCL UMA device")
}

fn main() -> Result<()> {
    // Windows defaults the main thread to a 1 MiB stack, which clap's unoptimized
    // debug Command builder can overflow; run on an 8 MiB stack matching Linux.
    let handle = std::thread::Builder::new()
        .name("dubu-main".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(8 * 1024 * 1024)
                .build()?
                .block_on(async_main())
        })
        .context("failed to spawn dubu main thread")?;
    handle
        .join()
        .map_err(|_| anyhow::anyhow!("dubu main thread panicked"))?
}

async fn async_main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Info => {
            let dev = init_device(&cli.backend)?;
            let (stack, npu) = resolve_stack_config(&dev, cli.config.as_deref())?;
            cmd_info(&dev, Some(&stack), Some(&npu))
        }
        Commands::Config { json } => {
            let dev = init_device(&cli.backend)?;
            let (stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            info_cmd::cmd_config(&dev, &stack, json)
        }
        Commands::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            ctx,
            max_batch,
            kv_dtype,
            no_repack,
            speculative_ngram,
            speculative_mtp,
            speculative_self_draft,
            speculative_k,
            moe_spec_expert_budget,
            dist,
            ssd,
            lora,
            npu,
        } => {
            let dev = init_device(&cli.backend)?;
            let model = setup_cmd::resolve_model_input(&model);
            let (mut stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            ssd.apply_to(&mut stack.ssd)?;
            npu.apply_to(&mut stack.npu)?;
            if let Some(c) = ctx {
                stack.engine.default_context_len = c;
            }
            if let Some(b) = max_batch {
                stack.engine.default_max_batch = b;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            run_cmd::cmd_run(
                dev,
                model,
                &prompt,
                max_tokens,
                temperature,
                &stack,
                kv_dt,
                !no_repack,
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_k,
                moe_spec_expert_budget,
                dist.to_config()?,
                lora.parse_specs()?,
            )
        }
        Commands::Bench { action } => match *action {
            BenchAction::Rdma { iters, dist } => run_cmd::cmd_rdma_bench(iters, dist.to_config()?),
            BenchAction::Synthetic {
                iters,
                save_calibration,
            } => {
                let dev = init_device(&cli.backend)?;
                let (stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                bench_cmd::cmd_bench(
                    dev,
                    None,
                    true,
                    false,
                    save_calibration,
                    false,
                    false,
                    true,
                    iters,
                    &stack,
                    &npu_probe,
                    KvDType::F16,
                    1,
                    None,
                    None,
                    false,
                    false,
                    false,
                    0,
                    None,
                    DistConfig::default(),
                    Vec::new(),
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
                bench_cmd::cmd_bench(
                    dev,
                    None,
                    false,
                    true,
                    save_calibration,
                    false,
                    false,
                    true,
                    iters,
                    &stack,
                    &npu_probe,
                    KvDType::F16,
                    1,
                    None,
                    None,
                    false,
                    false,
                    false,
                    0,
                    None,
                    DistConfig::default(),
                    Vec::new(),
                )
            }
            BenchAction::QuantLab { iters } => {
                let dev = init_device(&cli.backend)?;
                let (stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
                bench_cmd::cmd_bench(
                    dev,
                    None,
                    false,
                    false,
                    false,
                    true,
                    false,
                    true,
                    iters,
                    &stack,
                    &npu_probe,
                    KvDType::F16,
                    1,
                    None,
                    None,
                    false,
                    false,
                    false,
                    0,
                    None,
                    DistConfig::default(),
                    Vec::new(),
                )
            }
            BenchAction::Model {
                model,
                profile,
                no_repack,
                iters,
                ctx,
                max_batch,
                kv_dtype,
                batch_decode,
                prompt_len,
                gen_len,
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_k,
                moe_spec_expert_budget,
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
                    stack.engine.default_context_len = c;
                }
                if let Some(b) = max_batch {
                    stack.engine.default_max_batch = b;
                }
                stack.validate()?;
                let kv_dt =
                    info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
                bench_cmd::cmd_bench(
                    dev,
                    Some(model),
                    false,
                    false,
                    false,
                    false,
                    profile,
                    !no_repack,
                    iters,
                    &stack,
                    &npu_probe,
                    kv_dt,
                    batch_decode,
                    prompt_len,
                    gen_len,
                    speculative_ngram,
                    speculative_mtp,
                    speculative_self_draft,
                    speculative_k,
                    moe_spec_expert_budget,
                    dist.to_config()?,
                    lora.parse_specs()?,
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
            speculative_ngram,
            speculative_mtp,
            speculative_self_draft,
            speculative_k,
            moe_spec_expert_budget,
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
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_draft_k: speculative_k,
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
                stack.engine.default_context_len = c;
            }
            if let Some(b) = max_batch {
                stack.engine.default_max_batch = b;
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
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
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
                moe_spec_expert_budget,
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
                stack.engine.default_context_len = c;
            }
            if let Some(b) = max_batch {
                stack.engine.default_max_batch = b;
            }
            stack.validate()?;
            let kv_dt = info_cmd::resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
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
        } => {
            let parsed_size = size
                .as_deref()
                .map(dubu_core::parse_size_spec_gib)
                .transpose()?;
            let eff_tp = resolve_quantize_tp(tp, parsed_size);
            let eff_budget_gb = budget_gb.or_else(|| parsed_size.map(|(gib, _)| gib));
            let eff_recipe = recipe.unwrap_or_else(|| "budget".to_owned());
            quantize::run_quantize(quantize::QuantizeArgs {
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
        Commands::Models { action } => setup_cmd::run_models(action),
        Commands::Up(args) => {
            let up_args = args.clone();
            let prepared =
                tokio::task::spawn_blocking(move || setup_cmd::prepare_up(&up_args)).await??;
            let dev = init_device(&cli.backend)?;
            let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
            if let Some(c) = args.ctx {
                stack.engine.default_context_len = c;
            }
            if let Some(b) = args.max_batch {
                stack.engine.default_max_batch = b;
            }
            stack.validate()?;
            let kv_dt =
                info_cmd::resolve_kv_dtype(args.kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            println!("Starting Dubu server:");
            println!("  Model : {}", prepared.model_id);
            println!("  File  : {}", prepared.model_path.display());
            println!("  API   : http://{}:{}/v1", prepared.host, prepared.port);
            println!(
                "  Try   : curl http://{}:{}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}'",
                prepared.host, prepared.port, prepared.model_id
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
