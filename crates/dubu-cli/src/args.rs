#[cfg(feature = "cluster")]
use std::ffi::OsString;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use dubu_engine::engine::{LoraDtype, LoraExecMode, LoraLoadSpec};

#[cfg(all(feature = "bench", feature = "diffusion"))]
use crate::cmd::bench_media;
#[cfg(feature = "bench")]
use crate::cmd::eval;
use crate::cmd::{admin, setup};
use crate::output;

const AFTER_HELP: &str = "\
Workflow:
  dubu                        Auto-detect hardware & open interactive TUI (TTY)
  dubu chat [model]           Streamlined interactive streaming chat REPL
  dubu run \"Hello!\"           One-shot generation (or pass -i for REPL)
  dubu serve [model]          Headless OpenAI-compatible server (127.0.0.1:13828)

Models & Optimization:
  dubu models                 Matrix view (--uncensored, --fit, --media, --installed)
  dubu pull <model>           Download & verify a catalog or Hugging Face model
  dubu quantize <in> --size   Quantize/shard GGUF or safetensors into .dubu
  dubu bench <suite>          Run LLM, media, hardware, cluster, or matrix benches

Operations & Diagnostics:
  dubu cluster status         Inspect USB4 links, topology, and live nodes
  dubu server status          Control live server (load/unload/sleep/wake/kv)
  dubu deps status            Manage verified NPU/DXC/RDMA runtime dependencies
  dubu doctor [--fix]         Check hardware/runtime readiness and apply fixes
  dubu config show            Inspect or edit layered dubu.toml settings
  dubu completions bash       Generate shell completions (bash/zsh/fish/powershell)
";

#[derive(Parser)]
#[command(
    name = "dubu",
    version,
    about = "dubu (dubu-stack): topology-aware, multi-tier AI inference for Strix Halo, Mac, iGPUs, and all hardware",
    styles = output::clap_styles(),
    after_help = AFTER_HELP,
)]
pub(crate) struct Cli {
    /// Path to dubu.toml (layered over hardware defaults, before DUBU_* env and -s)
    #[arg(short = 'c', long, global = true)]
    pub config: Option<PathBuf>,
    /// Repeatable config override (`section.key=value`), highest precedence
    #[arg(short = 's', long = "set", global = true, action = ArgAction::Append, value_name = "KEY=VALUE")]
    pub sets: Vec<String>,
    /// Compute backend override: auto, wgpu, vulkan, dx12, metal, metal-native, hip, cuda, cpu
    #[arg(long, global = true)]
    pub backend: Option<String>,
    /// Dubu server URL (shared by TUI, run -i, models, server, and doctor)
    #[arg(long, global = true)]
    pub url: Option<String>,
    /// Optional local `catalog/` directory override for TUI and catalog lookups
    #[arg(long, global = true, help_heading = "Hub & Catalog")]
    pub catalog_dir: Option<PathBuf>,
    /// Emit machine-readable JSON output where supported
    #[arg(long, global = true, default_value_t = false)]
    pub json: bool,
    /// Suppress non-essential output
    #[arg(short = 'q', long, global = true, default_value_t = false)]
    pub quiet: bool,
    /// Increase diagnostic logging verbosity
    #[arg(short = 'v', long, global = true, default_value_t = false)]
    pub verbose: bool,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[cfg(feature = "serve")]
const SERVE_AFTER_HELP: &str = "\
Optional overrides via -s/--set (run `dubu config keys` for all keys):
  -s ssd.offload=auto|always|off     Table streaming (auto=headroom, always=lowest RAM, off=RAM/GPU)
  -s npu.mode=auto|off|draft|hybrid  On-die NPU offloading strategy
  -s server.max_concurrent_requests=8
  -s server.reasoning=true
";

const RUN_AFTER_HELP: &str = "\
Optional overrides via -s/--set (run `dubu config keys` for all keys):
  -s ssd.offload=auto|always|off     Table streaming (auto=headroom, always=lowest RAM, off=RAM/GPU)
  -s npu.mode=auto|off|draft|hybrid  On-die NPU offloading strategy
  -s engine.speculative.strategy=ngram -s engine.speculative.k=4
";

#[derive(Args, Clone, Debug, Default)]
pub(crate) struct PowerUserArgs {
    /// Reasoning effort level: off, low, medium, high, xhigh
    #[arg(long, help_heading = "Sampling & Constraints")]
    pub reasoning_effort: Option<String>,
    /// Constrain output with a JSON Schema (file path or inline JSON object)
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub schema: Option<String>,
    /// Constrain output with a GBNF/Lark grammar file
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub grammar: Option<PathBuf>,
    /// Top-K sampling cutoff
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub top_k: Option<usize>,
    /// Top-P nucleus probability
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub top_p: Option<f32>,
    /// Min-P relative probability filter (0..=1)
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub min_p: Option<f32>,
    /// DRY repetition penalty multiplier
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub dry_multiplier: Option<f32>,
    /// Multiplicative repetition penalty
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub rep_penalty: Option<f32>,
    /// Additive frequency penalty
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub freq_penalty: Option<f32>,
    /// Additive presence penalty
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub pres_penalty: Option<f32>,
    /// Locally typical sampling threshold (0..=1)
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub typical_p: Option<f32>,
    /// Top-N-Sigma statistical cutoff
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub top_n_sigma: Option<f32>,
    /// Mirostat sampling mode (0 or 2)
    #[arg(long, help_heading = "Sampling & Profiles")]
    pub mirostat: Option<u8>,
    /// Idle keep-alive / TTL duration (e.g. 5m, 300, 0, -1)
    #[arg(long, alias = "ttl", help_heading = "Sampling & Profiles")]
    pub keep_alive: Option<String>,
}

#[derive(Args, Clone, Debug, Default)]
pub(crate) struct LoraCliArgs {
    /// LoRA adapter specs (`path`, `name=path`, or `name=path@scale`)
    #[arg(long = "lora", help_heading = "LoRA Adapters")]
    pub lora: Vec<String>,
    /// LoRA execution mode: auto, naive, scale-folded, fused, packed, bgmv, moe-fused, merged-q8, merged-bf16
    #[arg(long, default_value = "auto", help_heading = "LoRA Adapters")]
    pub lora_mode: String,
    /// Optional LoRA runtime storage override dtype: f16, bf16, f32
    #[arg(long, help_heading = "LoRA Adapters")]
    pub lora_dtype: Option<String>,
}

impl LoraCliArgs {
    pub(crate) fn parse_specs(&self) -> Result<Vec<LoraLoadSpec>> {
        let mode: LoraExecMode = self.lora_mode.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        let dtype: Option<LoraDtype> = match self.lora_dtype.as_deref() {
            Some(s) => Some(s.parse().map_err(|e| anyhow::anyhow!("{e}"))?),
            None => None,
        };
        let mut out = Vec::with_capacity(self.lora.len());
        for raw in &self.lora {
            let (name, rest) = if let Some((n, r)) = raw.split_once('=') {
                ensure!(!n.is_empty(), "empty LoRA adapter name in '{raw}'");
                (Some(n.to_owned()), r)
            } else {
                (None, raw.as_str())
            };
            let (path_str, scale) = if let Some((p, sc)) = rest.rsplit_once('@')
                && let Ok(parsed_scale) = sc.parse::<f32>()
            {
                (p, parsed_scale)
            } else {
                (rest, 1.0f32)
            };
            out.push(LoraLoadSpec {
                path: PathBuf::from(path_str),
                name,
                scale,
                mode,
                dtype,
            });
        }
        Ok(out)
    }
}

#[cfg(feature = "bench")]
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum HardwareSuiteArg {
    Autotune,
    Synthetic,
    Npu,
    QuantLab,
    Rdma,
    Sim,
    All,
}

#[cfg(feature = "bench")]
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum SnapshotKindArg {
    Logits,
    Acts,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum DoctorFixArg {
    Auto,
    Deps,
    Npu,
    Dxc,
    Rdma,
    Wddm,
    Ttm,
}

#[derive(Subcommand, Debug)]
pub(crate) enum DepsAction {
    /// Show probed host/GPU/NPU/RDMA/media readiness and managed artifacts
    Status {
        /// Optional JSON manifest extending or overriding pinned artifacts
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// List pinned and manifest runtime artifacts
    List {
        /// Optional JSON manifest extending or overriding pinned artifacts
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Show artifacts for all operating systems and architectures
        #[arg(long, default_value_t = false)]
        all: bool,
    },
    /// Download, SHA-256-verify, and install managed runtime dependencies
    Install {
        /// Target dependency group: all, npu, dxc, rdma (also accepts gpu, media, host)
        #[arg(default_value = "all")]
        target: String,
        /// Plan actions without downloading or modifying files
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Re-download and overwrite artifacts even if already present
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Mirror base URL overriding upstream download URLs
        #[arg(long)]
        mirror: Option<String>,
        /// Optional JSON manifest extending or overriding pinned artifacts
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Verify installed managed runtime artifacts against marker files and SHA-256 records
    Verify {
        /// Optional JSON manifest extending or overriding pinned artifacts
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Remove leftover temporary download files from the managed runtime directory
    Clean {
        /// Report reclaimable files and bytes without deleting them
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

#[cfg(feature = "bench")]
#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum BenchAction {
    /// Run benchmark suite (defaults to quick probe on default_model; override via --preset)
    Run(Box<eval::EvalRunArgs>),
    /// Benchmark isolated layers, sub-model slices, or operator breakdowns
    Layers(Box<eval::EvalLayersArgs>),
    /// Benchmark native diffusion DiT blocks with synthetic weights across models and formats
    #[cfg(feature = "diffusion")]
    #[command(visible_alias = "diffusion")]
    Media(bench_media::BenchMediaArgs),
    /// Benchmark distributed USB4/RDMA transport or topology simulation
    Cluster {
        /// Number of timed iterations per cell
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// Also run deterministic multi-node topology simulation ablations
        #[arg(long, default_value_t = false)]
        sim: bool,
        /// Deterministic simulation seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run a unified multi-suite benchmark matrix (hardware, llm, media, cluster)
    Matrix {
        /// Comma-separated suites: hardware, media, cluster, llm
        #[arg(long, default_value = "hardware")]
        suites: String,
        /// Optional comma-separated LLM model paths/IDs for the `llm` suite
        #[arg(long)]
        models: Option<String>,
        /// Number of timed iterations for synthetic/cluster microbenchmarks
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// Write combined JSON report to this path
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Run synthetic UMA, NPU, quant-lab, RDMA, or topology simulation microbenchmarks
    Hardware {
        /// Benchmark suite to execute
        #[arg(value_enum, default_value_t = HardwareSuiteArg::Synthetic)]
        suite: HardwareSuiteArg,
        /// Number of timed iterations per benchmark cell
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// Deterministic simulation seed (for `sim` suite)
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Persist measured hardware/NPU calibration JSON for future runs
        #[arg(long, alias = "save", default_value_t = false)]
        save_calibration: bool,
    },
    /// Sweep LoRA execution modes (--lora) or synthesize a deterministic adapter (--synth)
    Lora {
        /// Base GGUF or .dubu model path
        model: PathBuf,
        /// LoRA adapter path to sweep across execution modes
        #[arg(long, conflicts_with = "synth")]
        lora: Option<PathBuf>,
        /// Output path to synthesize a deterministic synthetic LoRA adapter
        #[arg(long, conflicts_with = "lora")]
        synth: Option<PathBuf>,
        /// Comma-separated LoRA execution modes to sweep
        #[arg(
            long,
            default_value = "naive,scale-folded,fused,packed,bgmv,moe-fused,merged-q8,merged-bf16",
            help_heading = "Sweep Options"
        )]
        modes: String,
        /// Context capacity override for the sweep
        #[arg(long, help_heading = "Sweep Options")]
        ctx: Option<usize>,
        /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
        #[arg(long, help_heading = "Sweep Options")]
        kv_dtype: Option<String>,
        /// Optional LoRA runtime storage dtype (f16, bf16, f32)
        #[arg(long, help_heading = "Sweep Options")]
        lora_dtype: Option<String>,
        /// Adapter scaling factor
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Verify numerical drift against naive execution
        #[arg(long, default_value_t = false, help_heading = "Sweep Options")]
        check_drift: bool,
        /// Adapter rank for synthetic generation
        #[arg(long, default_value_t = 16, help_heading = "Synth Options")]
        rank: usize,
        /// Adapter alpha for synthetic generation
        #[arg(long, default_value_t = 32.0, help_heading = "Synth Options")]
        alpha: f32,
        /// Target layer preset (e.g. attn-dn, all)
        #[arg(long, default_value = "attn-dn", help_heading = "Synth Options")]
        preset: String,
        /// Weight dtype for synthetic adapter (f16, bf16, f32)
        #[arg(long, default_value = "f16", help_heading = "Synth Options")]
        dtype: String,
        /// Deterministic RNG seed for synthetic generation
        #[arg(long, default_value_t = 42, help_heading = "Synth Options")]
        seed: u64,
        /// Output file format (gguf or safetensors)
        #[arg(long, default_value = "gguf", help_heading = "Synth Options")]
        format: String,
    },
    /// Capture a portable .dubu-log (logits) or .dubu-act (activations) reference snapshot
    Snapshot {
        /// Local GGUF or .dubu reference model path
        model: PathBuf,
        /// Snapshot artifact kind (logits or acts)
        #[arg(long, value_enum, default_value_t = SnapshotKindArg::Logits)]
        kind: SnapshotKindArg,
        /// Human-readable label recorded in snapshot metadata
        #[arg(long)]
        label: Option<String>,
        /// Layer selection for activation snapshots: all, 5, 0,1,15, or 0..4
        #[arg(long, default_value = "all")]
        layers: String,
        /// Fast partial loading: load only the first K layers
        #[arg(long)]
        load_layers: Option<usize>,
        /// Single prompt override for activation snapshots
        #[arg(long)]
        prompt: Option<String>,
        /// Context capacity override
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
        #[arg(long)]
        kv_dtype: Option<String>,
        /// Comma-separated domain=path corpora specs (for logits snapshots)
        #[arg(long)]
        corpora: Option<String>,
        /// Number of chunks to evaluate per corpus
        #[arg(long, default_value_t = 4)]
        chunks: usize,
        /// Token length per evaluation chunk
        #[arg(long, default_value_t = 512)]
        chunk_size: usize,
        /// Sliding-window stride between chunks
        #[arg(long, default_value_t = 256)]
        stride: usize,
        /// Logit storage mode (topk or full-f16)
        #[arg(long, default_value = "topk")]
        mode: String,
        /// Number of top logits saved per position when mode=topk
        #[arg(long, default_value_t = 64)]
        topk: u16,
        /// Skip SHA-256 hashing of large model files
        #[arg(long, default_value_t = false)]
        skip_model_hash: bool,
        /// Output snapshot file path (.dubu-log or .dubu-act)
        #[arg(short = 'o', long)]
        output: PathBuf,
    },
    /// Compare baseline and candidate benchmark runs against a promotion gate
    Compare(eval::CompareArgs),
    /// Compute the multi-objective Pareto frontier across 2+ benchmark run artifacts
    Frontier(eval::FrontierArgs),
}

#[derive(Subcommand, Debug)]
pub(crate) enum ConfigAction {
    /// Show resolved DubuConfig values and provenance
    Show {
        /// Show every resolved config key instead of the concise summary
        #[arg(long, default_value_t = false)]
        all: bool,
    },
    /// List valid config keys, env var names, and descriptions (optional substring filter)
    Keys {
        /// Filter keys by section or substring (e.g. `ssd`, `npu`, `cluster`)
        filter: Option<String>,
    },
    /// List built-in and custom execution recipes
    Recipes,
    /// List built-in quantization formats and codec tiers
    Formats,
    /// Update one or more keys in dubu.toml and validate
    Set {
        /// One or more `section.key=value` assignments
        #[arg(required = true, value_name = "KEY=VALUE")]
        pairs: Vec<String>,
    },
    /// Remove one or more keys from dubu.toml (restores hardware defaults)
    Unset {
        /// One or more `section.key` names to remove
        #[arg(required = true, value_name = "KEY")]
        keys: Vec<String>,
    },
    /// Validate a dubu.toml file (defaults to resolved config path)
    Validate {
        /// Optional path to a dubu.toml file to validate
        path: Option<PathBuf>,
    },
    /// Generate shell completion scripts (bash, zsh, fish, powershell)
    Completions {
        /// Target shell
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

#[cfg(feature = "cluster")]
#[derive(Subcommand, Debug)]
pub(crate) enum ClusterAction {
    /// Inspect cluster config, USB4/Thunderbolt links, and live server/gateway status
    Status {
        /// Explicit local USB4/Thunderbolt IPv4 override
        #[arg(long)]
        usb4_addr: Option<String>,
    },
    /// Route requests across inference servers listed in a JSON inventory
    Gateway {
        /// Path to nodes JSON inventory file
        nodes: PathBuf,
    },
    /// Bootstrap a Linux Docker Compose appliance workspace
    Init(setup::ApplianceInitArgs),
    /// Run a lockstep distributed worker node (rank > 0) using `[cluster]` config
    Worker {
        /// Local sharded model path (.dubu or GGUF)
        model: PathBuf,
        /// Context capacity override
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
        #[arg(long)]
        kv_dtype: Option<String>,
    },
    /// Supervise `dubu serve` behind an optional Pingap TLS terminator (Linux)
    Appliance {
        /// Explicit path to the `dubu` executable
        #[arg(long)]
        dubu_bin: Option<PathBuf>,
        /// Path to the `pingap` TLS proxy binary
        #[arg(long, default_value = "/opt/dubu/bin/pingap")]
        pingap_bin: PathBuf,
    },
    /// Run `docker compose` with Dubu's GPU/USB4/SELinux overlay selection
    Compose {
        /// Compose workspace directory
        #[arg(long, default_value = "deploy/compose")]
        dir: PathBuf,
        /// Arguments forwarded directly to `docker compose`
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<OsString>,
    },
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Interactive streaming chat REPL against a running server
    #[command(display_order = 1)]
    Chat {
        /// Optional model ID or alias (defaults to active server model)
        model: Option<String>,
        /// Maximum tokens per assistant turn
        #[arg(short = 'n', long, default_value_t = 512)]
        max_tokens: usize,
        /// Sampling temperature (0.0 = greedy)
        #[arg(short = 't', long)]
        temperature: Option<f32>,
        /// Optional initial system or user prompt
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        #[command(flatten)]
        power: PowerUserArgs,
    },
    /// Generate text once from a model, or pass `-i` for an interactive streaming REPL
    #[command(display_order = 2, after_help = RUN_AFTER_HELP)]
    Run {
        /// Optional positional `[PROMPT]` or `[MODEL] [PROMPT]` shorthand
        #[arg(value_name = "ARG")]
        args: Vec<String>,
        /// Model path or installed ID (overrides positional model)
        #[arg(short = 'm', long)]
        model: Option<PathBuf>,
        /// Prompt text (reads stdin when piped and omitted)
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Launch a lightweight interactive streaming chat REPL against a running server
        #[arg(short = 'i', long, default_value_t = false)]
        interactive: bool,
        /// Maximum tokens to generate
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,
        /// Sampling temperature (0.0 = greedy)
        #[arg(short = 't', long)]
        temperature: Option<f32>,
        /// Context capacity override
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
        #[arg(long)]
        kv_dtype: Option<String>,
        /// Execution recipe override (auto, universal, built-in hardware/workload recipe, or custom; see `dubu config recipes`)
        #[arg(long)]
        recipe: Option<String>,
        #[command(flatten)]
        power: PowerUserArgs,
        #[command(flatten)]
        lora: LoraCliArgs,
    },
    /// Start the headless OpenAI-compatible HTTP server (zero-arg = Router Mode)
    #[cfg(feature = "serve")]
    #[command(display_order = 3, after_help = SERVE_AFTER_HELP)]
    Serve {
        /// Optional local model path or installed model ID (omit for Router Mode)
        model: Option<String>,
        /// JSON array of staged CatalogModel entries for appliance/distributed serving
        #[arg(long, conflicts_with_all = ["model", "model_id", "lazy"])]
        catalog: Option<PathBuf>,
        /// Override exposed model ID for single-model serving
        #[arg(long, requires = "model")]
        model_id: Option<String>,
        /// HTTP bind host (defaults to dubu.toml or 127.0.0.1)
        #[arg(long)]
        host: Option<String>,
        /// HTTP bind port (defaults to dubu.toml or 13828)
        #[arg(long)]
        port: Option<u16>,
        /// Context capacity override
        #[arg(long)]
        ctx: Option<usize>,
        /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
        #[arg(long)]
        kv_dtype: Option<String>,
        /// Execution recipe override (auto, universal, built-in hardware/workload recipe, or custom; see `dubu config recipes`)
        #[arg(long)]
        recipe: Option<String>,
        /// Start with model unloaded until loaded via /admin/v1/models/{id}/load or first request
        #[arg(long, default_value_t = false)]
        lazy: bool,
        /// Enable embedded or upstream media routes (`[media]`)
        #[arg(long, default_value_t = false)]
        media: bool,
        /// Enable native upstream reasoning mode by default for chat completions
        #[arg(long, default_value_t = false)]
        reasoning: bool,
        /// Default idle sleep TTL duration (e.g. 5m, 300, 0, -1; sets DUBU_SLEEP_IDLE_SECONDS)
        #[arg(long, alias = "ttl")]
        keep_alive: Option<String>,
        #[command(flatten)]
        lora: LoraCliArgs,
    },
    /// Matrix view of models (standard/uncensored/media), fit rankings, and catalog ops
    #[command(display_order = 4)]
    Models {
        #[command(flatten)]
        filters: setup::ModelMatrixFilters,
        #[command(subcommand)]
        action: Option<setup::ModelsAction>,
    },
    /// Download and verify a GGUF or .dubu model from Hugging Face or the catalog
    #[command(display_order = 5)]
    Pull(setup::PullArgs),
    /// Initialize local dubu.toml workspace (use `dubu cluster init` for appliance setup)
    #[command(display_order = 6)]
    Init(setup::InitArgs),
    /// Quantize and shard a GGUF or HF safetensors model into .dubu files
    #[cfg(feature = "quantize")]
    #[command(display_order = 7)]
    Quantize {
        /// Input GGUF file or Hugging Face safetensors directory
        input: PathBuf,
        /// Target size ceiling (e.g. 20gb, 28gb, 100gb, 200gb-2node, or numeric GiB like 14.5)
        #[arg(long)]
        size: Option<String>,
        /// Output directory (defaults to `<input-stem>-dubu` or `<input-stem>-<size>`)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Importance matrix file for activation-weighted quantization
        #[arg(long, help_heading = "Advanced")]
        imatrix: Option<PathBuf>,
        /// Explicit tensor-parallel shard count (defaults to 1, or node count from --size)
        #[arg(long, help_heading = "Advanced")]
        tp: Option<usize>,
        /// Quantization recipe name (defaults to `budget`)
        #[arg(long, help_heading = "Advanced")]
        recipe: Option<String>,
        /// Worker threads (0 = auto)
        #[arg(long, default_value_t = 0, help_heading = "Advanced")]
        threads: usize,
        /// Print tensor/budget analysis without writing output shards
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        analyze: bool,
        /// Target workload profile for bit allocation (default: general)
        #[arg(long, default_value = "general", help_heading = "Advanced")]
        workload: String,
        /// Expected serving context length for KV budget accounting
        #[arg(long, help_heading = "Advanced")]
        ctx: Option<usize>,
        /// Expected serving batch size for budget accounting
        #[arg(long, default_value_t = 1, help_heading = "Advanced")]
        batch: usize,
        /// Optional D/N compute-to-parameter ratio hint
        #[arg(long, help_heading = "Advanced")]
        d_over_n: Option<f64>,
        /// Enable correlated-Hessian BlockLDLQ error feedback
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        block_ldlq: bool,
        /// Enable end-to-end QP scale recovery
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        e2e_qp: bool,
        /// Enable annealed Gumbel-Softmax joint code/scale refinement
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        gsq: bool,
        /// Enable empirical sampled-row distortion profiling
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        empirical: bool,
        /// Optional binary Hessian archive (.dubu-hes) for calibration
        #[arg(long, help_heading = "Advanced")]
        hessians: Option<PathBuf>,
        /// Optional KLD/distortion sensitivity JSON overrides
        #[arg(long, help_heading = "Advanced")]
        sensitivity: Option<PathBuf>,
        /// Run native multi-domain auto-calibration before quantizing (dynamic-hq)
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        auto_calibrate: bool,
        /// Directory for writing auto-calibration imatrix, Hessians, and sensitivity.json
        #[arg(long, help_heading = "Advanced")]
        calibrate_out: Option<PathBuf>,
        /// Number of adaptive calibration chunks to evaluate (default: 6)
        #[arg(long, default_value_t = 6, help_heading = "Advanced")]
        calibrate_chunks: usize,
        /// Repeatable custom calibration corpus `<domain>=<path>` overrides
        #[arg(
            long = "calibration-corpus",
            value_name = "DOMAIN=PATH",
            help_heading = "Advanced"
        )]
        calibration_corpus: Vec<String>,
        /// Optional LoRA adapter to fold into weights before quantization
        #[arg(long, help_heading = "Advanced")]
        lora: Option<PathBuf>,
    },
    /// Run performance, quantization, layer, hardware, simulation, and LoRA benchmarks
    #[cfg(feature = "bench")]
    #[command(display_order = 8)]
    Bench {
        #[command(subcommand)]
        action: Box<BenchAction>,
    },
    /// Bootstrap appliances, run distributed workers, inspect USB4/nodes, or Compose stacks
    #[cfg(feature = "cluster")]
    #[command(display_order = 9)]
    Cluster {
        #[command(subcommand)]
        action: ClusterAction,
    },
    /// Manage a live server's models, load/unload, sleep/wake, LoRAs, and KV cache
    #[command(display_order = 10)]
    Server {
        #[command(subcommand)]
        action: admin::AdminAction,
    },
    /// Show live server status, workspace summary, and GPU/RAM/NPU/USB4 readiness
    #[command(display_order = 11)]
    Doctor {
        /// Apply host fix (`auto` when flag is passed without value, or `deps`, `npu`, `dxc`, `rdma`, `wddm`, `ttm`)
        #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "auto")]
        fix: Option<DoctorFixArg>,
        /// Target WDDM shared-memory commit percentage of physical RAM (50..=95)
        #[arg(long)]
        percent: Option<u32>,
        /// Reset WDDM dxgmms2 commit-limit registry override (Windows)
        #[arg(long, default_value_t = false)]
        reset: bool,
        /// DRI render device path for Linux TTM checks
        #[arg(long, default_value = "/dev/dri/renderD128")]
        render_device: String,
        /// Explicit local USB4/Thunderbolt IPv4 override
        #[arg(long)]
        usb4_addr: Option<String>,
        /// Optional RFC Section D.9 topology TOML file to parse and validate
        #[arg(long)]
        topology: Option<PathBuf>,
    },
    /// Inspect, install, verify, and clean managed NPU/DXC/RDMA runtime dependencies
    #[command(display_order = 12)]
    Deps {
        #[command(subcommand)]
        action: Option<DepsAction>,
    },
    /// Inspect, validate, or edit dubu.toml configuration and generate completions
    #[command(display_order = 13)]
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Generate shell completion scripts (bash, zsh, fish, powershell)
    #[command(display_order = 14)]
    Completions {
        /// Target shell
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}
