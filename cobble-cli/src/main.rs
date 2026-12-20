use std::io::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};

use cobble_backend_cpu::CpuBackend;
use cobble_core::{gguf, Backend, PipelinePlan, PipelineSession};
use cobble_net::pair::advertised_ip;
use cobble_net::JoinTicket;
use cobble_node::{
    KeyStore, Listener, RemoteBackend, ServerIdentity, ShardCache, ShardProgress, TokenRegistry,
    WorkerConfig,
};

const DEFAULT_MODEL_REPO: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
const DEFAULT_MODEL_FILE: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
const DEFAULT_CLUSTER: &str = "cobble";

#[derive(Parser, Debug)]
#[command(
    name = "cobble",
    about = "Distributed LLM inference for heterogeneous edge clusters"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    #[command(flatten)]
    generate: GenerateArgs,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run as a worker node: serve pipeline stages to a coordinator.
    Serve(ServeArgs),
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Address to listen on. Port 0 lets the OS choose.
    #[arg(long, default_value = "0.0.0.0:7777")]
    listen: SocketAddr,

    /// Cluster this node will join. A coordinator offering a different name is refused.
    #[arg(long, default_value = DEFAULT_CLUSTER)]
    cluster: String,

    /// Host or IP to put in the join ticket. Defaults to this machine's LAN address.
    #[arg(long)]
    advertise: Option<String>,
}

#[derive(Args, Debug)]
struct GenerateArgs {
    /// Prompt to generate from.
    #[arg(long, default_value = "Write a haiku about rivers.")]
    prompt: String,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,

    /// Path to a local GGUF model (downloads the default model if omitted).
    #[arg(long)]
    model_path: Option<PathBuf>,

    /// Path to a local tokenizer.json (downloads the default if omitted).
    #[arg(long)]
    tokenizer_path: Option<PathBuf>,

    /// Split the model at this layer: stage 0 runs [0, split), stage 1 the rest.
    #[arg(long)]
    split: Option<usize>,

    /// Backend for stage 2 (the upper layer span): "cpu" or "openvino". With
    /// --node this selects the backend the *remote* node instantiates.
    #[arg(long, default_value = "cpu")]
    stage2: String,

    /// Run stage 2 on another machine. Takes the join ticket printed by
    /// `cobble serve` (a cobble://join?... URI), which carries the address and
    /// the certificate fingerprint to pin.
    #[arg(long, value_name = "TICKET")]
    node: Option<String>,

    /// Carve the remote stage's layers out of the model and send them to the
    /// node, instead of expecting it to already have the file. Cached on both
    /// ends, so this is paid once per (model, span) per node.
    #[arg(long, requires = "node")]
    ship_weights: bool,

    /// Feed the raw prompt to the model instead of wrapping it in the qwen2
    /// chat template.
    #[arg(long)]
    raw_prompt: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Serve(args)) => serve(args),
        None => generate(cli.generate),
    }
}

// ---------------------------------------------------------------------------
// worker
// ---------------------------------------------------------------------------

fn serve(args: ServeArgs) -> Result<()> {
    let runtime = tokio::runtime::Runtime::new().context("start tokio runtime")?;

    // Persisted, because peers remember this node by its certificate
    // fingerprint: a new certificate on every start would invalidate every
    // stored node key and force a fresh QR scan after each restart.
    let cache = ShardCache::default_location();
    cache
        .ensure_dir()
        .context("create cobble cache directory")?;
    let identity = ServerIdentity::load_or_generate(&cache.root().join("node-identity"))
        .context("load node identity")?;
    let fingerprint = identity.fingerprint();
    let listener = runtime
        .block_on(async { Listener::bind(args.listen, &identity) })
        .with_context(|| format!("bind {}", args.listen))?;
    let bound = listener.local_addr()?;

    // An explicit --listen address is a deliberate choice and must win: probing
    // the route table would otherwise advertise the LAN IP for a node bound to
    // loopback, producing a ticket that cannot work.
    let host = match args.advertise {
        Some(h) => h,
        None if !bound.ip().is_unspecified() => bound.ip().to_string(),
        None => match advertised_ip() {
            Some(ip) => ip.to_string(),
            // A loopback address here would produce a ticket that silently
            // fails from every other machine; say so instead of pretending.
            None => {
                eprintln!(
                    "warning: no LAN address found; the ticket below only works on this machine. \
                     Pass --advertise <ip> to override."
                );
                bound.ip().to_string()
            }
        },
    };

    // Credentials persist beside the shard cache, so a coordinator paired
    // before a restart reconnects with its key instead of needing a new ticket.
    let mut registry = TokenRegistry::load(cache.root().join("join-registry"))
        .context("load credential registry")?;
    let token = registry.issue_join_token().context("mint a join token")?;
    let known_peers = registry.key_count();

    let config = WorkerConfig::new(args.cluster.clone())
        .with_cache(cache)
        .with_auth(registry);
    let ticket = JoinTicket {
        host,
        port: bound.port(),
        fingerprint,
        token,
        cluster: args.cluster,
    };

    eprintln!(
        "cobble node `{}` listening on {bound} ({} cores, backends: {})",
        config.node_name,
        cobble_node::profile::collect(&config.node_name).cpu_cores,
        cobble_node::profile::available_backends().join(", "),
    );
    eprintln!(
        "join ticket (single use; {known_peers} peer(s) already paired):\n  {}\n",
        ticket.to_uri()
    );
    eprintln!(
        "run a coordinator with:\n  cobble --split <n> --node '{}'\n",
        ticket.to_uri()
    );

    let listener = Arc::new(listener);
    runtime.block_on(async {
        tokio::select! {
            result = cobble_node::serve(listener.clone(), config) => result.map_err(anyhow::Error::from),
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\nshutting down");
                listener.shutdown().await;
                Ok(())
            }
        }
    })
}

// ---------------------------------------------------------------------------
// coordinator
// ---------------------------------------------------------------------------

fn resolve_files(args: &GenerateArgs) -> Result<(PathBuf, PathBuf)> {
    // from_env: honor HF_HOME (the default ~/.cache/huggingface may not be writable).
    let api = hf_hub::HFClientSync::new().context("init hf-hub")?;
    let model_path = match &args.model_path {
        Some(p) => p.clone(),
        None => {
            eprintln!(
                "fetching {DEFAULT_MODEL_REPO}/{DEFAULT_MODEL_FILE} (cached after first run)..."
            );
            api.model("Qwen", "Qwen2.5-0.5B-Instruct-GGUF")
                .download_file()
                .filename(DEFAULT_MODEL_FILE)
                .send()
                .context("download GGUF model")?
        }
    };
    let tokenizer_path = match &args.tokenizer_path {
        Some(p) => p.clone(),
        None => api
            .model("Qwen", "Qwen2.5-0.5B-Instruct")
            .download_file()
            .filename("tokenizer.json")
            .send()
            .context("download tokenizer.json")?,
    };
    Ok((model_path, tokenizer_path))
}

fn make_local_stage2(kind: &str) -> Result<Box<dyn Backend>> {
    match kind {
        "cpu" => Ok(Box::new(CpuBackend::new())),
        #[cfg(feature = "openvino")]
        "openvino" => Ok(Box::new(cobble_backend_openvino::OpenVinoBackend::new())),
        #[cfg(not(feature = "openvino"))]
        "openvino" => bail!("this build has the openvino feature disabled"),
        other => bail!("unknown stage2 backend `{other}` (expected cpu|openvino)"),
    }
}

/// A stable name for a model file, used as the shard cache key. Includes the
/// length so two different models that happen to share a filename cannot be
/// served each other's weights out of a warm cache.
fn model_id(path: &Path) -> String {
    let name = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    match std::fs::metadata(path) {
        Ok(m) => format!("{name}-{}", m.len()),
        Err(_) => name,
    }
}

/// Report shard transfer on one rewritten stderr line.
fn report_shard(progress: ShardProgress, last_percent: &mut u64) {
    match progress {
        ShardProgress::AlreadyPresent => eprintln!("node already has this stage's weights"),
        ShardProgress::Carving => eprintln!("carving this stage's layers out of the model..."),
        ShardProgress::Sending { sent, total } => {
            let percent = if total == 0 { 100 } else { sent * 100 / total };
            // Only redraw on whole-percent changes: a 100 MB shard is ~100
            // chunks, and a line per chunk would bury the rest of the output.
            if percent != *last_percent {
                *last_percent = percent;
                eprint!(
                    "\rsending weights: {percent:3}% ({:.1}/{:.1} MB)",
                    sent as f64 / 1e6,
                    total as f64 / 1e6
                );
                let _ = std::io::stderr().flush();
            }
        }
        ShardProgress::Done { total } => {
            eprintln!("\rsent {:.1} MB of weights          ", total as f64 / 1e6)
        }
    }
}

/// Connect stage 2 to a worker described by a join ticket.
///
/// The returned runtime must outlive the backend: every `Backend` call blocks
/// on it. Generation runs on this (non-runtime) thread, which is what
/// `RemoteBackend` requires.
fn connect_remote_stage2(
    ticket: &str,
    backend_kind: &str,
    cache: &ShardCache,
) -> Result<(RemoteBackend, tokio::runtime::Runtime)> {
    let ticket = JoinTicket::parse(ticket).context("parse --node join ticket")?;
    let runtime = tokio::runtime::Runtime::new().context("start tokio runtime")?;

    // Uses a key from an earlier pairing when we have one, so re-running with a
    // stale ticket still works even though its token has been spent.
    let keys = KeyStore::beside_cache(cache);
    let paired_before = keys.key_for(&ticket.fingerprint).is_some();
    let remote = RemoteBackend::connect_with_ticket(runtime.handle(), &ticket, backend_kind, &keys)
        .with_context(|| format!("connect to node {}:{}", ticket.host, ticket.port))?;

    let profile = remote.profile();
    eprintln!(
        "node {} at {}:{}: {} {}, {} cores, {} MB available, rtt {:.2?}{}",
        remote.node_id(),
        ticket.host,
        ticket.port,
        profile.os,
        profile.arch,
        profile.cpu_cores,
        profile.avail_ram_mb,
        remote.rtt(),
        if paired_before {
            " (using stored key)"
        } else {
            " (paired, key stored)"
        },
    );
    Ok((remote, runtime))
}

fn generate(args: GenerateArgs) -> Result<()> {
    if args.node.is_some() && args.split.is_none() {
        bail!("--node places stage 2 on another machine, so it needs --split <layer> too");
    }

    let (model_path, tokenizer_path) = resolve_files(&args)?;
    let meta = gguf::read_metadata(&model_path).context("read GGUF metadata")?;
    let cfg = gguf::extract_config(&meta).context("extract model config")?;
    eprintln!(
        "model: {} | {} layers, hidden {}, {} heads ({} kv), vocab {}",
        model_path.file_name().unwrap_or_default().to_string_lossy(),
        cfg.n_layers,
        cfg.hidden_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab_size,
    );

    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;

    let text = if args.raw_prompt {
        args.prompt.clone()
    } else {
        // qwen2 chat template, single user turn.
        format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            args.prompt
        )
    };
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let prompt_tokens = encoding.get_ids().to_vec();
    let eos_tokens: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|t| tokenizer.token_to_id(t))
        .collect();

    // Held for the whole run: dropping it would tear down the transport under
    // any remote stage.
    let cache = ShardCache::default_location();
    let mut _runtime = None;
    let (plan, stages): (PipelinePlan, Vec<Box<dyn Backend>>) = match args.split {
        None => (
            PipelinePlan::single(cfg.n_layers),
            vec![Box::new(CpuBackend::new())],
        ),
        Some(split) => {
            let plan = PipelinePlan::split_two(cfg.n_layers, split)?;
            let stage2: Box<dyn Backend> = match &args.node {
                Some(ticket) => {
                    let (mut remote, runtime) =
                        connect_remote_stage2(ticket, &args.stage2, &cache)?;
                    if args.ship_weights {
                        let mut last = u64::MAX;
                        remote.ship_weights(
                            &model_path,
                            &model_id(&model_path),
                            &cfg,
                            &plan.stages[1],
                            &cache,
                            |p| report_shard(p, &mut last),
                        )?;
                    }
                    _runtime = Some(runtime);
                    Box::new(remote)
                }
                None => make_local_stage2(&args.stage2)?,
            };
            (plan, vec![Box::new(CpuBackend::new()), stage2])
        }
    };
    let stage_names: Vec<String> = stages.iter().map(|s| s.name().to_string()).collect();
    eprintln!(
        "pipeline: {}",
        plan.stages
            .iter()
            .zip(&stage_names)
            .map(|(a, n)| format!("[{n}: layers {}..{}]", a.span.start, a.span.end))
            .collect::<Vec<_>>()
            .join(" -> ")
    );

    let mut session = PipelineSession::new(stages, plan)?;
    let load_start = std::time::Instant::now();
    session.load(&model_path, &cfg)?;
    eprintln!("loaded weights in {:.2?}", load_start.elapsed());

    let prefill_start = std::time::Instant::now();
    let mut token = session.prefill(&prompt_tokens)?;
    let prefill_time = prefill_start.elapsed();

    let mut generated = Vec::with_capacity(args.max_tokens);
    let mut printed_len = 0usize;
    let decode_start = std::time::Instant::now();
    for _ in 0..args.max_tokens {
        if eos_tokens.contains(&token) {
            break;
        }
        generated.push(token);
        // Incremental decode: re-render the full sequence so multi-byte
        // tokens (UTF-8 continuation) print correctly.
        let text = tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow::anyhow!("detokenize: {e}"))?;
        if text.len() > printed_len && !text.ends_with('\u{fffd}') {
            print!("{}", &text[printed_len..]);
            std::io::stdout().flush()?;
            printed_len = text.len();
        }
        token = session.decode_step(token)?;
    }
    let decode_time = decode_start.elapsed();
    println!();

    let n_gen = generated.len();
    eprintln!(
        "\n--- timing ---\nprompt: {} tokens, prefill {:.2?} ({:.1} tok/s)\ngenerated: {} tokens, decode {:.2?} ({:.1} tok/s)",
        prompt_tokens.len(),
        prefill_time,
        prompt_tokens.len() as f64 / prefill_time.as_secs_f64(),
        n_gen,
        decode_time,
        n_gen as f64 / decode_time.as_secs_f64(),
    );
    for (name, t) in session.stage_names().iter().zip(session.timings()) {
        eprintln!(
            "stage {name}: prefill {:.2?}, decode {:.2?} total ({:.2?}/step over {} steps)",
            t.prefill,
            t.decode,
            t.decode
                .checked_div(t.decode_steps.max(1) as u32)
                .unwrap_or_default(),
            t.decode_steps,
        );
    }
    Ok(())
}
