use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use clap::Args;

use crate::args::PowerUserArgs;
use crate::output;
use crate::profile_cmd;
use crate::server_client::{
    ChatRequestOptions, ChatStreamEvent, ChatTurn, StreamUsage, configured_client,
    format_turn_stats, load_response_format, parse_keep_alive_secs,
};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Model ID on the running server (defaults to the first loaded model)
    pub model: Option<String>,
    /// Optional system prompt prepended to the conversation
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature
    #[arg(short = 't', long)]
    pub temperature: Option<f32>,
    /// Optional maximum tokens per reply
    #[arg(short = 'n', long)]
    pub max_tokens: Option<usize>,
    /// Enable native reasoning mode for chat completions (opt-in)
    #[arg(long, default_value_t = false)]
    pub reasoning: bool,
    #[command(flatten)]
    pub power: PowerUserArgs,
}

pub async fn run_chat(
    args: ChatArgs,
    url_override: Option<&str>,
    config: Option<&std::path::Path>,
    sets: &[String],
) -> Result<()> {
    let profile = match args.power.profile.as_deref() {
        Some(name) => Some(profile_cmd::load_profile(name)?),
        None => None,
    };

    let (url, client) = configured_client(url_override, config, sets)?;
    let status = client.fetch_status().await;
    if !status.reachable {
        bail!(
            "Dubu server is not running at {url}. Start one with:\n  dubu serve\nOr point to a running server with --url <URL>."
        );
    }

    let mut active_model = args
        .model
        .or_else(|| profile.as_ref().and_then(|p| p.model.clone()))
        .unwrap_or_else(|| {
            status
                .models
                .iter()
                .find(|m| m.state == "loaded")
                .or_else(|| status.models.first())
                .map(|m| m.id.clone())
                .unwrap_or_default()
        });
    if active_model.is_empty() {
        bail!(
            "no models are registered on {url}. Start serving a model with `dubu serve <model>`."
        );
    }

    let mut temperature = args
        .temperature
        .or_else(|| profile.as_ref().and_then(|p| p.temperature))
        .unwrap_or(0.7);
    let max_tokens = args
        .max_tokens
        .or_else(|| profile.as_ref().and_then(|p| p.max_tokens));
    let mut reasoning_effort = args
        .power
        .reasoning_effort
        .clone()
        .or_else(|| profile.as_ref().and_then(|p| p.reasoning_effort.clone()));
    if let Some(ref eff) = reasoning_effort {
        anyhow::ensure!(
            dubu::tooling::tokenizer::ReasoningEffort::parse(eff).is_some(),
            "invalid --reasoning-effort '{eff}' (expected off, low, medium, high, or xhigh)"
        );
    }
    let mut enable_thinking: Option<bool> = args.reasoning.then_some(true);

    let schema_raw = args
        .power
        .schema
        .as_deref()
        .or_else(|| profile.as_ref().and_then(|p| p.schema.as_deref()));
    let response_format = schema_raw.map(load_response_format).transpose()?;

    let grammar_path = args
        .power
        .grammar
        .as_ref()
        .or_else(|| profile.as_ref().and_then(|p| p.grammar.as_ref()));
    let grammar = match grammar_path {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .with_context(|| format!("failed to read grammar file {}", path.display()))?,
        ),
        None => None,
    };

    let keep_alive = args
        .power
        .keep_alive
        .clone()
        .or_else(|| profile.as_ref().and_then(|p| p.keep_alive.clone()));
    if let Some(ref ka) = keep_alive {
        let _ = parse_keep_alive_secs(ka)?;
    }

    let mirostat = args
        .power
        .mirostat
        .or_else(|| profile.as_ref().and_then(|p| p.mirostat));
    if let Some(m) = mirostat {
        anyhow::ensure!(matches!(m, 0 | 2), "mirostat must be 0 or 2");
    }

    let base_opts = ChatRequestOptions {
        temperature,
        max_tokens,
        top_k: args
            .power
            .top_k
            .or_else(|| profile.as_ref().and_then(|p| p.top_k)),
        top_p: args
            .power
            .top_p
            .or_else(|| profile.as_ref().and_then(|p| p.top_p)),
        enable_thinking,
        reasoning_effort: reasoning_effort.clone(),
        min_p: args
            .power
            .min_p
            .or_else(|| profile.as_ref().and_then(|p| p.min_p)),
        typical_p: args
            .power
            .typical_p
            .or_else(|| profile.as_ref().and_then(|p| p.typical_p)),
        top_n_sigma: args
            .power
            .top_n_sigma
            .or_else(|| profile.as_ref().and_then(|p| p.top_n_sigma)),
        dry_multiplier: args
            .power
            .dry_multiplier
            .or_else(|| profile.as_ref().and_then(|p| p.dry_multiplier)),
        rep_penalty: args
            .power
            .rep_penalty
            .or_else(|| profile.as_ref().and_then(|p| p.rep_penalty)),
        freq_penalty: args
            .power
            .freq_penalty
            .or_else(|| profile.as_ref().and_then(|p| p.freq_penalty)),
        pres_penalty: args
            .power
            .pres_penalty
            .or_else(|| profile.as_ref().and_then(|p| p.pres_penalty)),
        mirostat,
        response_format,
        grammar,
        keep_alive,
    };

    println!(
        "{}  {} {}",
        output::cyan(&output::bold("DUBU Chat")),
        output::dim("model:"),
        output::bold(&active_model)
    );
    if let Some(ref p) = profile {
        println!("{}", output::dim(&format!("Profile: {}", p.name)));
    }
    println!(
        "{}",
        output::dim(&format!(
            "Connected to {url} · /help for commands, Ctrl+C cancels reply, /exit to quit"
        ))
    );
    println!();

    let mut history: Vec<ChatTurn> = Vec::new();
    let system_prompt = args
        .system
        .as_deref()
        .or_else(|| profile.as_ref().and_then(|p| p.system.as_deref()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(sys) = system_prompt {
        history.push(ChatTurn {
            role: "system".to_owned(),
            content: sys.to_owned(),
        });
    }
    let mut last_stats: Option<(usize, u64, Option<StreamUsage>)> = None;
    let stdin = io::stdin();
    let mut line = String::new();

    loop {
        print!("{} ", output::cyan(&output::bold(">")));
        io::stdout().flush()?;
        line.clear();
        let read = stdin.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if let Some(cmd) = prompt.strip_prefix('/') {
            let mut parts = cmd.split_whitespace();
            match parts.next().unwrap_or("") {
                "exit" | "quit" | "q" => break,
                "help" | "h" => {
                    println!(
                        "{}",
                        output::dim(
                            "Commands: /help  /models  /model [id]  /think [on|off|auto|low|medium|high|xhigh]  /temp [val]  /system [text]  /clear  /stats  /exit"
                        )
                    );
                }
                "clear" => {
                    let system = history.first().filter(|t| t.role == "system").cloned();
                    history.clear();
                    if let Some(sys) = system {
                        history.push(sys);
                    }
                    println!("{}", output::dim("Conversation cleared."));
                }
                "stats" => {
                    if let Some((toks, ms, ref usage)) = last_stats {
                        println!(
                            "{}",
                            output::dim(&format!(
                                "Last turn: {}",
                                format_turn_stats(toks, ms, usage.as_ref())
                            ))
                        );
                    } else {
                        println!("{}", output::dim("No turns completed yet."));
                    }
                }
                "think" => match parts.next() {
                    Some("on") | Some("true") | Some("1") => {
                        enable_thinking = Some(true);
                        reasoning_effort = None;
                        println!("{}", output::dim("Reasoning: on"));
                    }
                    Some("off") | Some("false") | Some("0") => {
                        enable_thinking = Some(false);
                        reasoning_effort = Some("off".to_owned());
                        println!("{}", output::dim("Reasoning: off"));
                    }
                    Some("auto") | Some("default") => {
                        enable_thinking = None;
                        reasoning_effort = None;
                        println!("{}", output::dim("Reasoning: auto (server default)"));
                    }
                    Some(level)
                        if matches!(
                            level.to_ascii_lowercase().as_str(),
                            "low" | "medium" | "high" | "xhigh"
                        ) =>
                    {
                        let norm = level.to_ascii_lowercase();
                        enable_thinking = Some(true);
                        reasoning_effort = Some(norm.clone());
                        println!("{}", output::dim(&format!("Reasoning effort: {norm}")));
                    }
                    Some(other) => {
                        println!(
                            "{}",
                            output::yellow(&format!(
                                "Unknown /think mode '{other}' (expected on, off, auto, low, medium, high, or xhigh)."
                            ))
                        );
                    }
                    None => {
                        let label = if let Some(ref eff) = reasoning_effort {
                            eff.as_str()
                        } else {
                            match enable_thinking {
                                Some(true) => "on",
                                Some(false) => "off",
                                None => "auto (server default)",
                            }
                        };
                        println!("{}", output::dim(&format!("Reasoning: {label}")));
                    }
                },
                "temp" => {
                    if let Some(raw) = parts.next() {
                        match raw.parse::<f32>() {
                            Ok(t) if t.is_finite() && (0.0..=2.0).contains(&t) => {
                                temperature = t;
                                println!("{}", output::dim(&format!("Temperature: {t:.2}")));
                            }
                            _ => {
                                println!(
                                    "{}",
                                    output::yellow(
                                        "Temperature must be a number between 0.0 and 2.0."
                                    )
                                );
                            }
                        }
                    } else {
                        println!("{}", output::dim(&format!("Temperature: {temperature:.2}")));
                    }
                }
                "system" => {
                    let rest = cmd.strip_prefix("system").unwrap_or("").trim();
                    if rest.is_empty() {
                        if let Some(sys) = history.first().filter(|t| t.role == "system") {
                            println!("{}", output::dim(&format!("System: {}", sys.content)));
                        } else {
                            println!("{}", output::dim("System: <none>"));
                        }
                    } else if rest.eq_ignore_ascii_case("clear")
                        || rest.eq_ignore_ascii_case("none")
                    {
                        if history.first().is_some_and(|t| t.role == "system") {
                            history.remove(0);
                        }
                        println!("{}", output::dim("System prompt cleared."));
                    } else {
                        if history.first().is_some_and(|t| t.role == "system") {
                            history[0].content = rest.to_owned();
                        } else {
                            history.insert(
                                0,
                                ChatTurn {
                                    role: "system".to_owned(),
                                    content: rest.to_owned(),
                                },
                            );
                        }
                        println!("{}", output::dim("System prompt updated."));
                    }
                }
                "models" | "model" => {
                    if let Some(next_id) = parts.next() {
                        active_model = next_id.to_owned();
                        println!(
                            "{}",
                            output::dim(&format!("Switched model to {active_model}."))
                        );
                    } else {
                        let st = client.fetch_status().await;
                        let ids: Vec<String> = st
                            .models
                            .iter()
                            .map(|m| {
                                let mark = if m.id == active_model { "*" } else { "" };
                                format!("{}{mark} ({})", m.id, m.state)
                            })
                            .collect();
                        println!(
                            "{}",
                            output::dim(&format!(
                                "Active: {active_model}  Available: {}",
                                ids.join(", ")
                            ))
                        );
                    }
                }
                other => {
                    println!(
                        "{}",
                        output::yellow(&format!(
                            "Unknown command '/{other}'. Type /help for commands."
                        ))
                    );
                }
            }
            continue;
        }

        history.push(ChatTurn {
            role: "user".to_owned(),
            content: prompt.to_owned(),
        });

        let mut req_opts = base_opts.clone();
        req_opts.temperature = temperature;
        req_opts.enable_thinking = enable_thinking;
        req_opts.reasoning_effort = reasoning_effort.clone();

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_sig = Arc::clone(&cancel);
        let mut assistant_text = String::new();
        let mut saw_reasoning = false;
        let mut closed_reasoning = false;
        let mut stream_err: Option<String> = None;
        let mut cancelled = false;

        {
            let stream_fut =
                client.stream_chat_with_options(&active_model, &history, &req_opts, cancel, |ev| {
                    match ev {
                        ChatStreamEvent::Reasoning(chunk) => {
                            if !saw_reasoning {
                                saw_reasoning = true;
                                print!("{}", output::dim("<think> "));
                            }
                            print!("{}", output::dim(&chunk));
                            let _ = io::stdout().flush();
                        }
                        ChatStreamEvent::Content(chunk) => {
                            if saw_reasoning && !closed_reasoning {
                                closed_reasoning = true;
                                println!("{}", output::dim(" </think>"));
                            }
                            assistant_text.push_str(&chunk);
                            print!("{chunk}");
                            let _ = io::stdout().flush();
                        }
                        ChatStreamEvent::Done {
                            tokens,
                            elapsed_ms,
                            usage,
                        } => {
                            last_stats = Some((tokens, elapsed_ms, usage));
                        }
                        ChatStreamEvent::Error(err) => {
                            stream_err = Some(err);
                        }
                    }
                });
            tokio::pin!(stream_fut);
            tokio::select! {
                _ = &mut stream_fut => {}
                _ = tokio::signal::ctrl_c() => {
                    cancel_sig.store(true, Ordering::Relaxed);
                    cancelled = true;
                }
            }
        }

        if saw_reasoning && !closed_reasoning {
            println!("{}", output::dim(" </think>"));
        } else {
            println!();
        }

        if cancelled {
            println!("{}", output::dim("  [cancelled]"));
            if assistant_text.is_empty() {
                history.pop();
            } else {
                history.push(ChatTurn {
                    role: "assistant".to_owned(),
                    content: assistant_text,
                });
            }
        } else if let Some(err) = stream_err {
            eprintln!("{}", output::red(&format!("error: {err}")));
            history.pop();
        } else {
            history.push(ChatTurn {
                role: "assistant".to_owned(),
                content: assistant_text,
            });
            if let Some((toks, ms, ref usage)) = last_stats {
                println!(
                    "{}",
                    output::dim(&format!(
                        "  [{}]",
                        format_turn_stats(toks, ms, usage.as_ref())
                    ))
                );
            }
        }
        println!();
    }
    Ok(())
}
