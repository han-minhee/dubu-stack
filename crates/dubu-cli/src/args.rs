use std::ffi::OsString;
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use dubu::tooling::engine::{LoraDtype, LoraExecMode, LoraLoadSpec};

use crate::{chat_cmd, eval, output, setup_cmd};

const AFTER_HELP: &str = "\
Quick start:
  dubu                        Open the interactive TUI (in a terminal)
  dubu init --pull            Initialize dubu.toml and download qwen3-0.6b
  dubu pull qwen3-0.6b        Download a catalog or Hugging Face model
  dubu serve                  Start OpenAI/Anthropic Router Mode server on 127.0.0.1:13828
  dubu chat                   Stream a conversation with a running server
  dubu run \"Hello!\"           Run one-shot local inference
  dubu doctor                 Show server status, GPU/RAM/NPU/USB4 readiness, and workspace
  dubu config                 Inspect effective layered dubu.toml configuration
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
    /// Dubu server URL (shared by TUI, chat, models, and doctor)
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

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum HardwareSuiteArg {
    Synthetic,
    Npu,
    QuantLab,
    Rdma,
    Sim,
    All,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum SnapshotKindArg {
    Logits,
    Acts,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum DoctorFixArg {
    Wddm,
    Ttm,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum BenchAction {
    /// Run benchmark suite (defaults to quick probe on default_model; override via --preset)
    Run(Box<eval::EvalRunArgs>),
    /// Benchmark isolated layers, sub-model slices, or operator breakdowns
    Layers(Box<eval::EvalLayersArgs>),
    /// Run synthetic UMA, NPU, quant-lab, RDMA, or topology simulation microbenchmarks
    Hardware {
        #[arg(value_enum, default_value_t = HardwareSuiteArg::Synthetic)]
        suite: HardwareSuiteArg,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        /// Deterministic simulation seed (for `sim` suite)
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = false)]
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
        #[arg(
            long,
            default_value = "naive,scale-folded,fused,packed,bgmv,moe-fused,merged-q8,merged-bf16",
            help_heading = "Sweep Options"
        )]
        modes: String,
        #[arg(long, help_heading = "Sweep Options")]
        ctx: Option<usize>,
        #[arg(long, help_heading = "Sweep Options")]
        kv_dtype: Option<String>,
        #[arg(long, help_heading = "Sweep Options")]
        lora_dtype: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = false, help_heading = "Sweep Options")]
        check_drift: bool,
        #[arg(long, default_value_t = 16, help_heading = "Synth Options")]
        rank: usize,
        #[arg(long, default_value_t = 32.0, help_heading = "Synth Options")]
        alpha: f32,
        #[arg(long, default_value = "attn-dn", help_heading = "Synth Options")]
        preset: String,
        #[arg(long, default_value = "f16", help_heading = "Synth Options")]
        dtype: String,
        #[arg(long, default_value_t = 42, help_heading = "Synth Options")]
        seed: u64,
        #[arg(long, default_value = "gguf", help_heading = "Synth Options")]
        format: String,
    },
    /// Capture a portable .dubu-log (logits) or .dubu-act (activations) reference snapshot
    Snapshot {
        /// Local GGUF or .dubu reference model path
        model: PathBuf,
        #[arg(long, value_enum, default_value_t = SnapshotKindArg::Logits)]
        kind: SnapshotKindArg,
        #[arg(long)]
        label: Option<String>,
        #[arg(long, default_value = "all")]
        layers: String,
        #[arg(long)]
        load_layers: Option<usize>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long)]
        corpora: Option<String>,
        #[arg(long, default_value_t = 4)]
        chunks: usize,
        #[arg(long, default_value_t = 512)]
        chunk_size: usize,
        #[arg(long, default_value_t = 256)]
        stride: usize,
        #[arg(long, default_value = "topk")]
        mode: String,
        #[arg(long, default_value_t = 64)]
        topk: u16,
        #[arg(long, default_value_t = false)]
        skip_model_hash: bool,
        #[arg(short = 'o', long)]
        output: PathBuf,
    },
    /// Compare baseline and candidate benchmark runs against a promotion gate
    Compare(eval::CompareArgs),
    /// Compute the multi-objective Pareto frontier across 2+ benchmark run artifacts
    Frontier(eval::FrontierArgs),
    /// Ingest external harness results (lm-eval, EvalPlus, LiveCodeBench) into a run JSON
    Ingest(eval::IngestArgs),
}

#[derive(Subcommand, Debug)]
pub(crate) enum ConfigAction {
    /// Show resolved DubuConfig values, provenance, and compute plan
    Show,
    /// List all valid config keys, env var names, and descriptions
    Keys,
    /// Update one or more keys in dubu.toml and validate
    Set {
        #[arg(required = true, value_name = "KEY=VALUE")]
        pairs: Vec<String>,
    },
    /// Validate a dubu.toml file (defaults to resolved config path)
    Validate { path: Option<PathBuf> },
    /// Generate shell completion scripts (bash, zsh, fish, powershell)
    Completions {
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

#[derive(Subcommand, Debug)]
pub(crate) enum ClusterAction {
    /// Bootstrap a Linux Docker Compose appliance workspace
    Init(setup_cmd::ApplianceInitArgs),
    /// Run a lockstep distributed worker node (rank > 0) using `[cluster]` config
    Worker {
        model: PathBuf,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
    },
    /// Supervise `dubu serve` behind an optional Pingap TLS terminator (Linux)
    Appliance {
        #[arg(long)]
        dubu_bin: Option<PathBuf>,
        #[arg(long, default_value = "/opt/dubu/bin/pingap")]
        pingap_bin: PathBuf,
    },
    /// Run `docker compose` with Dubu's GPU/USB4/SELinux overlay selection
    Compose {
        #[arg(long, default_value = "deploy/compose")]
        dir: PathBuf,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<OsString>,
    },
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Initialize local dubu.toml workspace (use `dubu cluster init` for appliance setup)
    Init(setup_cmd::InitArgs),
    /// Download and verify a GGUF or .dubu model from Hugging Face or the catalog
    Pull(setup_cmd::PullArgs),
    /// Generate text once from a GGUF, .dubu, or installed model
    Run {
        /// Optional positional `[PROMPT]` or `[MODEL] [PROMPT]` shorthand
        #[arg(value_name = "ARG")]
        args: Vec<String>,
        #[arg(short = 'm', long)]
        model: Option<PathBuf>,
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(short = 't', long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[command(flatten)]
        lora: LoraCliArgs,
    },
    /// Interactive streaming chat against a running Dubu server
    Chat(chat_cmd::ChatArgs),
    /// Route requests across inference servers listed in a JSON file
    Gateway { nodes: PathBuf },
    /// Start the unified OpenAI/Anthropic HTTP server (zero-arg = Router Mode)
    Serve {
        /// Optional local model path or installed model ID (omit for Router Mode)
        model: Option<String>,
        /// JSON array of staged CatalogModel entries for appliance/distributed serving
        #[arg(long, conflicts_with_all = ["model", "model_id", "lazy"])]
        catalog: Option<PathBuf>,
        #[arg(long, requires = "model")]
        model_id: Option<String>,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        /// Start with model unloaded until loaded via /admin/v1/models/{id}/load or first request
        #[arg(long, default_value_t = false)]
        lazy: bool,
        /// Enable embedded or upstream media routes (`[media]`)
        #[arg(long, default_value_t = false)]
        media: bool,
        /// Enable native upstream reasoning mode by default for chat completions (or set DUBU_REASONING=1)
        #[arg(long, default_value_t = false)]
        reasoning: bool,
        #[command(flatten)]
        lora: LoraCliArgs,
    },
    /// Quantize and shard a GGUF or HF safetensors model into .dubu files
    Quantize {
        /// Input GGUF file or Hugging Face safetensors directory
        input: PathBuf,
        /// Target size ceiling (e.g. 20gb, 28gb, 100gb, 200gb-2node, or numeric GiB like 14.5)
        #[arg(long)]
        size: Option<String>,
        /// Output directory (defaults to `<input-stem>-dubu` or `<input-stem>-<size>`)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        #[arg(long, help_heading = "Advanced")]
        imatrix: Option<PathBuf>,
        #[arg(long, help_heading = "Advanced")]
        tp: Option<usize>,
        #[arg(long, help_heading = "Advanced")]
        recipe: Option<String>,
        #[arg(long, default_value_t = 0, help_heading = "Advanced")]
        threads: usize,
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        analyze: bool,
        #[arg(long, default_value = "general", help_heading = "Advanced")]
        workload: String,
        #[arg(long, help_heading = "Advanced")]
        ctx: Option<usize>,
        #[arg(long, default_value_t = 1, help_heading = "Advanced")]
        batch: usize,
        #[arg(long, help_heading = "Advanced")]
        d_over_n: Option<f64>,
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        block_ldlq: bool,
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        e2e_qp: bool,
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        gsq: bool,
        #[arg(long, default_value_t = false, help_heading = "Advanced")]
        empirical: bool,
        #[arg(long, help_heading = "Advanced")]
        hessians: Option<PathBuf>,
        #[arg(long, help_heading = "Advanced")]
        sensitivity: Option<PathBuf>,
        #[arg(long, help_heading = "Advanced")]
        lora: Option<PathBuf>,
    },
    /// Manage installed models, fit rankings, catalog bundles, and artifact verification
    Models {
        #[command(subcommand)]
        action: Option<setup_cmd::ModelsAction>,
    },
    /// Run performance, quantization, layer, hardware, simulation, and LoRA benchmarks
    Bench {
        #[command(subcommand)]
        action: Box<BenchAction>,
    },
    /// Inspect, validate, or edit dubu.toml configuration and generate completions
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Show live server status, workspace summary, and GPU/RAM/NPU/USB4 readiness
    Doctor {
        /// Apply host memory fix (`wddm` on Windows, `ttm` on Linux)
        #[arg(long, value_enum)]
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
    /// Bootstrap appliances, run distributed workers, or manage Compose stacks
    Cluster {
        #[command(subcommand)]
        action: ClusterAction,
    },
}
