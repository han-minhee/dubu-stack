use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};
use clap::Args;

use crate::output;
use crate::server_client::{ChatStreamEvent, ChatTurn, ServerClient, resolve_server_url};

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// Model ID on the running server (defaults to the first loaded model)
    pub model: Option<String>,
    /// Dubu server URL (defaults to DUBU_URL, dubu.toml, or http://127.0.0.1:13828)
    #[arg(long)]
    pub url: Option<String>,
    /// Optional system prompt prepended to the conversation
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature
    #[arg(short = 't', long, default_value_t = 0.7)]
    pub temperature: f32,
    /// Optional maximum tokens per reply
    #[arg(short = 'n', long)]
    pub max_tokens: Option<usize>,
}

pub async fn run_chat(args: ChatArgs) -> Result<()> {
    let url = resolve_server_url(args.url.as_deref());
    let client = ServerClient::new(url.clone());
    let status = client.fetch_status().await;
    if !status.reachable {
        bail!(
            "Dubu server is not running at {url}. Start one with:\n  dubu serve\nOr point to a running server with --url <URL>."
        );
    }

    let mut active_model = match args.model {
        Some(m) => m,
        None => status
            .models
            .iter()
            .find(|m| m.state == "loaded")
            .or_else(|| status.models.first())
            .map(|m| m.id.clone())
            .unwrap_or_default(),
    };
    if active_model.is_empty() {
        bail!(
            "no models are registered on {url}. Start serving a model with `dubu serve <model>`."
        );
    }

    println!(
        "{}  {} {}",
        output::cyan(&output::bold("DUBU Chat")),
        output::dim("model:"),
        output::bold(&active_model)
    );
    println!(
        "{}",
        output::dim(&format!(
            "Connected to {url} · type /help for commands, /exit to quit"
        ))
    );
    println!();

    let mut history: Vec<ChatTurn> = Vec::new();
    if let Some(sys) = args
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        history.push(ChatTurn {
            role: "system".to_owned(),
            content: sys.to_owned(),
        });
    }
    let mut last_stats: Option<(usize, u64)> = None;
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
                        output::dim("Commands: /help  /model [id]  /clear  /stats  /exit")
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
                    if let Some((toks, ms)) = last_stats {
                        let tps = if ms > 0 {
                            toks as f64 / (ms as f64 / 1000.0)
                        } else {
                            0.0
                        };
                        println!(
                            "{}",
                            output::dim(&format!(
                                "Last turn: {toks} chunks in {ms} ms ({tps:.1} tok/s)"
                            ))
                        );
                    } else {
                        println!("{}", output::dim("No turns completed yet."));
                    }
                }
                "model" => {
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
                                if m.id == active_model {
                                    format!("{}*", m.id)
                                } else {
                                    m.id.clone()
                                }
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

        let cancel = Arc::new(AtomicBool::new(false));
        let mut assistant_text = String::new();
        let mut saw_reasoning = false;
        let mut closed_reasoning = false;
        let mut stream_err: Option<String> = None;

        client
            .stream_chat(
                &active_model,
                &history,
                args.temperature,
                args.max_tokens,
                cancel,
                |ev| match ev {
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
                    ChatStreamEvent::Done { tokens, elapsed_ms } => {
                        last_stats = Some((tokens, elapsed_ms));
                    }
                    ChatStreamEvent::Error(err) => {
                        stream_err = Some(err);
                    }
                },
            )
            .await;

        if saw_reasoning && !closed_reasoning {
            println!("{}", output::dim(" </think>"));
        } else {
            println!();
        }

        if let Some(err) = stream_err {
            eprintln!("{}", output::red(&format!("error: {err}")));
            history.pop();
        } else {
            history.push(ChatTurn {
                role: "assistant".to_owned(),
                content: assistant_text,
            });
            if let Some((toks, ms)) = last_stats {
                let tps = if ms > 0 {
                    toks as f64 / (ms as f64 / 1000.0)
                } else {
                    0.0
                };
                println!(
                    "{}",
                    output::dim(&format!("  [{toks} chunks · {ms} ms · {tps:.1} tok/s]"))
                );
            }
        }
        println!();
    }
    Ok(())
}
