use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use dubu_core::core::DubuConfig;
use dubu_dist::dist::{DistConfig, ParallelMode};
use dubu_engine::engine::{Engine, EngineConfig, GenerateParams, SpeculativeConfig, TokenEvent};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;

use crate::args::PowerUserArgs;
use crate::server_client::{
    ChatRequestOptions, ChatStreamEvent, ChatTurn, configured_client, load_response_format,
    parse_keep_alive_secs,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_run(
    dev: Device,
    model_path: PathBuf,
    prompt: &str,
    max_tokens: usize,
    temperature: Option<f32>,
    stack: &DubuConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    speculative: SpeculativeConfig,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::engine::LoraLoadSpec>,
    power: &PowerUserArgs,
    json: bool,
    quiet: bool,
) -> Result<()> {
    let eff_temp = temperature.unwrap_or(0.0);
    let eff_top_k = power.top_k.unwrap_or(40);
    let eff_top_p = power.top_p.unwrap_or(0.95);
    if let Some(ref s) = power.schema {
        let _ = load_response_format(s)?;
    }
    if let Some(ref g) = power.grammar {
        let _ = std::fs::read_to_string(g)
            .with_context(|| format!("failed to read grammar file {}", g.display()))?;
    }
    if let Some(ref ka) = power.keep_alive {
        let _ = parse_keep_alive_secs(ka)?;
    }
    if let Some(ref eff) = power.reasoning_effort {
        anyhow::ensure!(
            dubu_tokenizer::tokenizer::ReasoningEffort::parse(eff).is_some(),
            "invalid --reasoning-effort '{eff}' (expected off, low, medium, high, or xhigh)"
        );
    }
    let has_server_only_flags = power.schema.is_some()
        || power.grammar.is_some()
        || power.min_p.is_some()
        || power.dry_multiplier.is_some()
        || power.rep_penalty.is_some()
        || power.freq_penalty.is_some()
        || power.pres_penalty.is_some()
        || power.typical_p.is_some()
        || power.top_n_sigma.is_some()
        || power.mirostat.is_some()
        || power.reasoning_effort.is_some();
    if has_server_only_flags && !quiet {
        eprintln!(
            "warning: advanced grammar/sampler/effort flags are validated here; use `dubu run -i` against `dubu serve` or `dubu-kimchi` for full server-side controls"
        );
    }

    let t_load = Instant::now();
    let engine = Engine::load_dist(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            memory_tiers: stack.memory.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget: speculative.expert_budget(),
            recipe: stack.engine.recipe.clone(),
            custom_recipes: stack.recipes.clone(),
            ..EngineConfig::default()
        },
        &dist_cfg,
    )?;
    if run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let params = GenerateParams {
        max_tokens,
        temperature: eff_temp,
        top_k: eff_top_k,
        top_p: eff_top_p,
        speculative,
        ..GenerateParams::default()
    };

    let (text, stats) = if json {
        let (text, _ids, stats) = engine.generate_text(prompt, &params)?;
        (text, stats)
    } else {
        let tokens = engine
            .tokenizer
            .encode(prompt, engine.tokenizer.add_bos_token);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<TokenEvent>();
        let printer = std::thread::spawn(move || {
            let mut full = String::new();
            let mut stdout = io::stdout().lock();
            while let Some(ev) = rx.blocking_recv() {
                if !ev.text.is_empty() {
                    full.push_str(&ev.text);
                    let _ = stdout.write_all(ev.text.as_bytes());
                    let _ = stdout.flush();
                }
            }
            full
        });
        let (_ids, stats) = engine.generate_tokens(&tokens, &params, Some(tx))?;
        let text = printer.join().unwrap_or_default();
        println!();
        (text, stats)
    };
    let _ = engine.shutdown_workers();

    if json {
        let doc = serde_json::json!({
            "model": model_path,
            "prompt": prompt,
            "text": text,
            "stats": {
                "load_ms": load_ms,
                "prompt_tokens": stats.prompt_tokens,
                "prefix_reused_tokens": stats.prefix_reused_tokens,
                "generated_tokens": stats.generated_tokens,
                "ttft_ms": stats.ttft_ms,
                "prefill_tok_s": stats.prefill_tok_s,
                "decode_tok_s": stats.decode_tok_s,
                "effective_bandwidth_gbs": stats.effective_bandwidth_gbs,
                "peak_bandwidth_pct": stats.peak_bandwidth_pct,
                "kernel_launches": stats.kernel_launches,
                "draft_proposed_tokens": stats.draft_proposed_tokens,
                "draft_accepted_tokens": stats.draft_accepted_tokens,
            }
        });
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }

    if !quiet {
        eprintln!(
            "\n--- dubu-engine stats (load {:.1} ms) ---\nprompt: {} tok (reused {}), prefill: {:.2} tok/s (TTFT {:.1} ms)\ndecode: {} tok, {:.2} tok/s | eff BW: {:.2} GB/s ({:.1}% peak) | launches: {}",
            load_ms,
            stats.prompt_tokens,
            stats.prefix_reused_tokens,
            stats.prefill_tok_s,
            stats.ttft_ms,
            stats.generated_tokens,
            stats.decode_tok_s,
            stats.effective_bandwidth_gbs,
            stats.peak_bandwidth_pct,
            stats.kernel_launches
        );
        if stats.draft_proposed_tokens > 0 {
            eprintln!(
                "speculative: accepted {}/{} draft tokens ({:.1}% accept)",
                stats.draft_accepted_tokens,
                stats.draft_proposed_tokens,
                (stats.draft_accepted_tokens as f64 / stats.draft_proposed_tokens as f64) * 100.0,
            );
        }
    }
    Ok(())
}

pub(crate) fn run_if_worker_rank(engine: &Engine, dist_cfg: &DistConfig) -> Result<bool> {
    if dist_cfg.mode != ParallelMode::None && dist_cfg.world_size > 1 && dist_cfg.rank > 0 {
        eprintln!(
            "dubu worker rank {}/{} ready (GPU resident: {:.2} MiB)",
            dist_cfg.rank,
            dist_cfg.world_size,
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        );
        engine.run_worker_loop()?;
        return Ok(true);
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_run_interactive(
    url_override: Option<&str>,
    config_path: Option<&std::path::Path>,
    sets: &[String],
    model: Option<PathBuf>,
    positional: Vec<String>,
    max_tokens: usize,
    temperature: Option<f32>,
    power: &PowerUserArgs,
) -> Result<()> {
    let (url, client) = configured_client(url_override, config_path, sets)?;
    let status = client.fetch_status().await;
    if !status.reachable {
        anyhow::bail!(
            "no running dubu server at {url}. Start one with `dubu serve`, or use `dubu-kimchi` for full agent chat."
        );
    }

    let chosen_model = model
        .and_then(|p| p.to_str().map(str::to_owned))
        .or_else(|| positional.into_iter().next())
        .or_else(|| {
            status
                .models
                .iter()
                .find(|m| m.state == "loaded")
                .or_else(|| status.models.first())
                .map(|m| m.id.clone())
        })
        .unwrap_or_else(|| "default".to_owned());

    let response_format = power
        .schema
        .as_deref()
        .map(load_response_format)
        .transpose()?;
    let grammar = power
        .grammar
        .as_deref()
        .map(|g| {
            std::fs::read_to_string(g)
                .with_context(|| format!("failed to read grammar file {}", g.display()))
        })
        .transpose()?;
    if let Some(ref ka) = power.keep_alive {
        let _ = parse_keep_alive_secs(ka)?;
    }

    let opts = ChatRequestOptions {
        temperature: temperature.unwrap_or(0.7),
        max_tokens: (max_tokens > 0).then_some(max_tokens),
        top_k: power.top_k,
        top_p: power.top_p,
        enable_thinking: None,
        reasoning_effort: power.reasoning_effort.clone(),
        min_p: power.min_p,
        typical_p: power.typical_p,
        top_n_sigma: power.top_n_sigma,
        dry_multiplier: power.dry_multiplier,
        rep_penalty: power.rep_penalty,
        freq_penalty: power.freq_penalty,
        pres_penalty: power.pres_penalty,
        mirostat: power.mirostat,
        response_format,
        grammar,
        keep_alive: power.keep_alive.clone(),
    };

    eprintln!("dubu REPL -> {url} (model: {chosen_model}). Commands: /clear, /exit (or Ctrl+D).");
    let mut history: Vec<ChatTurn> = Vec::new();
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        eprint!("> ");
        let _ = io::stderr().flush();
        line.clear();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            eprintln!();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/exit" | "/quit" => break,
            "/clear" => {
                history.clear();
                eprintln!("(history cleared)");
                continue;
            }
            _ => {}
        }

        history.push(ChatTurn {
            role: "user".to_owned(),
            content: trimmed.to_owned(),
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let mut assistant = String::new();
        let mut in_reasoning = false;
        let mut errored = false;
        client
            .stream_chat_with_options(&chosen_model, &history, &opts, cancel, |ev| match ev {
                ChatStreamEvent::Reasoning(chunk) => {
                    if !in_reasoning {
                        eprint!("[thinking] ");
                        in_reasoning = true;
                    }
                    eprint!("{chunk}");
                    let _ = io::stderr().flush();
                }
                ChatStreamEvent::Content(chunk) => {
                    if in_reasoning {
                        eprintln!();
                        in_reasoning = false;
                    }
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                    assistant.push_str(&chunk);
                }
                ChatStreamEvent::Done { .. } => {
                    if in_reasoning {
                        eprintln!();
                    }
                    println!();
                }
                ChatStreamEvent::Error(err) => {
                    if in_reasoning {
                        eprintln!();
                    }
                    eprintln!("\nerror: {err}");
                    errored = true;
                }
            })
            .await;
        if errored {
            history.pop();
        } else if !assistant.is_empty() {
            history.push(ChatTurn {
                role: "assistant".to_owned(),
                content: assistant,
            });
        }
    }
    Ok(())
}
