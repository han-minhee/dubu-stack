use std::ffi::OsString;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use dubu_core::{SsdOffloadConfig, SsdOffloadMode};
use dubu_dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_engine::{LoraDtype, LoraExecMode, LoraLoadSpec};

use crate::{chat_cmd, eval, output, setup_cmd};

const AFTER_HELP: &str = "\
Quick start:
  dubu                        Open the interactive TUI (in a terminal)
  dubu init --pull            Initialize dubu.toml and download qwen3-0.6b
  dubu pull qwen3-0.6b        Download a catalog or Hugging Face model
  dubu serve                  Start OpenAI/Anthropic Router Mode server on 127.0.0.1:13828
  dubu chat                   Stream a conversation with a running server
  dubu run \"Hello!\"           Run one-shot local inference
  dubu doctor                 Inspect GPU, RAM, WDDM/TTM, NPU, and USB4 status
  dubu config show            Inspect effective layered dubu.toml configuration
";

#[derive(Parser)]
#[command(
    name = "dubu",
    version,
    about = "DUBU (Distributed Unified Backend for UMA): pure-Rust AI inference for integrated GPUs",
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
                anyhow::ensure!(!n.is_empty(), "empty LoRA adapter name in '{raw}'");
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

#[derive(Args, Clone, Debug, Default)]
pub(crate) struct EngramGraftCliArgs {
    /// Post-hoc Layer-1 Engram graft safetensors adapter path (`bline-engram-graft-v1`)
    #[arg(long, help_heading = "Engram Graft")]
    pub engram_graft: Option<PathBuf>,
    /// Donor Engram `.dubu` lookup table path (requires `--engram-graft`)
    #[arg(long, requires = "engram_graft", help_heading = "Engram Graft")]
    pub engram_table: Option<PathBuf>,
    /// Optional explicit donor HuggingFace `tokenizer.json` path
    #[arg(long, requires = "engram_graft", help_heading = "Engram Graft")]
    pub engram_donor_tokenizer: Option<PathBuf>,
    /// Graft residual multiplier (0.0 = bit-exact parity off-switch, 1.0 = full)
    #[arg(long, default_value_t = 1.0, help_heading = "Engram Graft")]
    pub engram_alpha: f32,
    /// Optional gate threshold override (defaults to adapter metadata `calibrated_tau`)
    #[arg(long, help_heading = "Engram Graft")]
    pub engram_tau: Option<f32>,
    /// Permute donor hash indices deterministically (Arm-2 shuffled-hash control)
    #[arg(long, default_value_t = false, help_heading = "Engram Graft")]
    pub engram_shuffle: bool,
    /// Seed for `--engram-shuffle`
    #[arg(
        long,
        default_value_t = dubu_engine::EngramGraftSpec::DEFAULT_SHUFFLE_SEED,
        help_heading = "Engram Graft"
    )]
    pub engram_shuffle_seed: u64,
    /// Target injection layer index (default: 1)
    #[arg(long, default_value_t = 1, help_heading = "Engram Graft")]
    pub engram_layer: usize,
}

impl EngramGraftCliArgs {
    pub(crate) fn to_spec(&self) -> Result<Option<dubu_engine::EngramGraftSpec>> {
        let Some(ref adapter_path) = self.engram_graft else {
            return Ok(None);
        };
        let table_path = self
            .engram_table
            .clone()
            .context("--engram-graft requires --engram-table <engram-L1.dubu>")?;
        Ok(Some(dubu_engine::EngramGraftSpec {
            adapter_path: adapter_path.clone(),
            table_path,
            donor_tokenizer_path: self.engram_donor_tokenizer.clone(),
            alpha: self.engram_alpha,
            tau_override: self.engram_tau,
            shuffle: self.engram_shuffle,
            shuffle_seed: self.engram_shuffle_seed,
            layer_idx: self.engram_layer,
        }))
    }
}

#[derive(Args, Clone, Debug)]
pub(crate) struct DistArgs {
    /// Distributed mode: none, tp, pp, auto
    #[arg(long, default_value = "none", help_heading = "Distributed Cluster")]
    pub dist_mode: String,
    /// Total distributed ranks
    #[arg(long, default_value_t = 1, help_heading = "Distributed Cluster")]
    pub world_size: usize,
    /// This node's rank (0..world_size)
    #[arg(long, default_value_t = 0, help_heading = "Distributed Cluster")]
    pub rank: usize,
    /// Transport: auto, usb4, usb4-ip, usb4-rdma, tcp
    #[arg(long, default_value = "auto", help_heading = "Distributed Cluster")]
    pub transport: String,
    /// Path to usb4-rdma daemon Unix socket (Linux)
    #[arg(long, help_heading = "Distributed Cluster")]
    pub usb4_socket: Option<String>,
    /// Explicit local USB4/Thunderbolt IPv4 address override
    #[arg(long, help_heading = "Distributed Cluster")]
    pub usb4_addr: Option<String>,
    /// TCP bootstrap coordinator address (<host>:<port>)
    #[arg(
        long,
        default_value = "127.0.0.1:42100",
        help_heading = "Distributed Cluster"
    )]
    pub bootstrap: String,
    /// Collective wire dtype: bf16 or f32
    #[arg(long, default_value = "bf16", help_heading = "Distributed Cluster")]
    pub wire_dtype: String,
    /// Comma-separated pipeline layer counts per rank (e.g. 30,30) or `auto`
    #[arg(long, help_heading = "Distributed Cluster")]
    pub layer_split: Option<String>,
    /// Heterogeneous placement policy: balanced, memory, bandwidth
    #[arg(long, default_value = "balanced", help_heading = "Distributed Cluster")]
    pub hetero_policy: String,
}

impl DistArgs {
    pub(crate) fn to_config(&self) -> Result<DistConfig> {
        let split = match self.layer_split.as_deref().map(str::trim) {
            None | Some("") | Some("auto") | Some("AUTO") => None,
            Some(s) => Some(
                s.split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .context("invalid --layer-split")?,
            ),
        };
        Ok(DistConfig {
            mode: ParallelMode::parse(&self.dist_mode)?,
            transport: TransportKind::parse(&self.transport)?,
            wire_dtype: WireDType::parse(&self.wire_dtype)?,
            rank: self.rank,
            world_size: self.world_size,
            bootstrap_addr: self.bootstrap.clone(),
            usb4_socket: self.usb4_socket.clone(),
            usb4_addr: self.usb4_addr.clone(),
            layer_split: split,
            hetero_policy: HeteroPolicy::parse(&self.hetero_policy)?,
        })
    }
}

#[derive(Args, Clone, Debug)]
pub(crate) struct SsdOffloadArgs {
    /// Engram/PLE SSD offload mode: auto, ssd, mmap, resident
    #[arg(long, help_heading = "SSD & KV Offload")]
    pub ssd_offload: Option<String>,
    /// DRAM hot-row cache budget in MiB for each SSD-offloaded table
    #[arg(long, help_heading = "SSD & KV Offload")]
    pub ssd_cache_mb: Option<u64>,
    /// Parallel worker threads for positional SSD reads and prefetching
    #[arg(long, help_heading = "SSD & KV Offload")]
    pub ssd_io_threads: Option<usize>,
    /// Disable Linux O_DIRECT and use buffered pread + POSIX_FADV_DONTNEED
    #[arg(long, default_value_t = false, help_heading = "SSD & KV Offload")]
    pub no_direct_io: bool,
    /// Optional directory for spilling cold paged KV prefix blocks to SSD
    #[arg(long, help_heading = "SSD & KV Offload")]
    pub kv_spill_dir: Option<PathBuf>,
    /// Maximum SSD spill capacity in MiB for cold paged KV prefix blocks
    #[arg(long, help_heading = "SSD & KV Offload")]
    pub kv_spill_max_mb: Option<u64>,
}

impl SsdOffloadArgs {
    pub(crate) fn apply_to(&self, dst: &mut SsdOffloadConfig) -> Result<()> {
        if let Some(ref mode) = self.ssd_offload {
            dst.mode = SsdOffloadMode::parse(mode)?;
        }
        if let Some(mb) = self.ssd_cache_mb {
            dst.dram_cache_bytes = mb.saturating_mul(1024 * 1024);
        }
        if let Some(threads) = self.ssd_io_threads {
            dst.io_threads = threads.clamp(1, 16);
        }
        if self.no_direct_io {
            dst.use_direct_io = false;
        }
        if let Some(ref dir) = self.kv_spill_dir {
            dst.kv_spill_dir = Some(dir.clone());
        }
        if let Some(mb) = self.kv_spill_max_mb {
            dst.kv_spill_max_bytes = mb.saturating_mul(1024 * 1024);
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum HardwareSuiteArg {
    Synthetic,
    Npu,
    QuantLab,
    Rdma,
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
    /// Run the 4-tier benchmark pipeline (or --quick for a fast throughput probe)
    Run(Box<eval::EvalRunArgs>),
    /// Benchmark isolated layers, sub-model slices, or operator breakdowns
    Layers(Box<eval::EvalLayersArgs>),
    /// Run synthetic UMA, NPU, quant-lab, or RDMA microbenchmarks
    Hardware {
        #[arg(long, value_enum, default_value_t = HardwareSuiteArg::Synthetic)]
        suite: HardwareSuiteArg,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        save_calibration: bool,
        #[command(flatten)]
        dist: DistArgs,
    },
    /// Run all 6 quarantined discrete-event topology simulation ablations (RFC Section G)
    Sim {
        /// Deterministic simulation seed
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Sweep LoRA execution modes on a loaded model
    Lora {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long)]
        lora: PathBuf,
        #[arg(
            long,
            default_value = "naive,scale-folded,fused,packed,bgmv,moe-fused,merged-q8,merged-bf16"
        )]
        modes: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value = "q8")]
        kv_dtype: String,
        #[arg(long)]
        lora_dtype: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = false)]
        check_drift: bool,
        #[arg(long, default_value = "auto")]
        ssd_offload: String,
    },
    /// Generate a deterministic synthetic LoRA GGUF or PEFT safetensors adapter
    SynthLora {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(short = 'o', long)]
        output: PathBuf,
        #[arg(long, default_value_t = 16)]
        rank: usize,
        #[arg(long, default_value_t = 32.0)]
        alpha: f32,
        #[arg(long, default_value = "attn-dn")]
        preset: String,
        #[arg(long, default_value = "f16")]
        dtype: String,
        #[arg(long, default_value_t = 0.01)]
        scale: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "gguf")]
        format: String,
    },
    /// Capture a portable .dubu-log (logits) or .dubu-act (activations) reference snapshot
    Snapshot {
        #[arg(long, value_enum, default_value_t = SnapshotKindArg::Logits)]
        kind: SnapshotKindArg,
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long)]
        label: Option<String>,
        #[arg(long, default_value = "all")]
        layers: String,
        #[arg(long)]
        load_layers: Option<usize>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value = "q8")]
        kv_dtype: String,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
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
        #[arg(long)]
        max_batch: Option<usize>,
        #[arg(long)]
        moe_spec_expert_budget: Option<usize>,
        #[command(flatten)]
        ssd: SsdOffloadArgs,
        #[command(flatten)]
        dist: DistArgs,
        #[command(flatten)]
        engram: EngramGraftCliArgs,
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
    /// Run a lockstep distributed worker node (rank > 0) using `[cluster]` config
    Worker {
        model: PathBuf,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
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

#[derive(Subcommand, Debug)]
pub(crate) enum CatalogAction {
    /// List known catalog LLM or media entries
    List {
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        /// List locked media models instead of LLMs
        #[arg(long, default_value_t = false)]
        media: bool,
        /// Filter media list by modality (`image`, `video`, `tts`, `stt`)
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
    /// Verify checked-in models, profiles, and media catalog manifests
    Verify {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Launch the interactive Dubu TUI dashboard and chat
    Tui {
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        #[arg(long)]
        hf_repo: Option<String>,
    },
    /// Initialize dubu.toml locally or bootstrap a Linux appliance workspace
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
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        #[command(flatten)]
        lora: LoraCliArgs,
        #[command(flatten)]
        engram: EngramGraftCliArgs,
    },
    /// Interactive streaming chat against a running Dubu server
    Chat(chat_cmd::ChatArgs),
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
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        /// Start with model unloaded until loaded via /admin/v1/models/{id}/load or first request
        #[arg(long, default_value_t = false)]
        lazy: bool,
        /// Enable embedded or upstream media routes (`[media]`)
        #[arg(long, default_value_t = false)]
        media: bool,
        #[command(flatten)]
        lora: LoraCliArgs,
        #[command(flatten)]
        engram: EngramGraftCliArgs,
    },
    /// Quantize and shard a GGUF or HF safetensors model into .dubu files
    Quantize {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long)]
        imatrix: Option<PathBuf>,
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long)]
        recipe: Option<String>,
        /// Target size-only ceiling (e.g. 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb)
        #[arg(long)]
        size: Option<String>,
        #[arg(short = 'o', long, default_value = ".")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        analyze: bool,
        #[arg(long)]
        budget_gb: Option<f64>,
        #[arg(long, default_value = "general")]
        workload: String,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long)]
        d_over_n: Option<f64>,
        #[arg(long, default_value_t = false)]
        block_ldlq: bool,
        #[arg(long, default_value_t = false)]
        e2e_qp: bool,
        #[arg(long)]
        lora: Option<PathBuf>,
    },
    /// Manage installed models, fit rankings, repacking, and media artifact checks
    Models {
        #[command(subcommand)]
        action: Option<setup_cmd::ModelsAction>,
    },
    /// Run performance, quantization, layer, hardware, and LoRA benchmarks
    Bench {
        #[command(subcommand)]
        action: Box<BenchAction>,
    },
    /// Show live server status, active models, and workspace summary
    Status {
        #[arg(long)]
        url: Option<String>,
    },
    /// Inspect, validate, or edit dubu.toml configuration and generate completions
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Inspect GPU, RAM, WDDM/TTM, NPU, USB4, and workspace readiness (with optional --fix)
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
    /// Run distributed workers, Linux appliance supervision, or Compose stacks
    Cluster {
        #[command(subcommand)]
        action: ClusterAction,
    },
    /// Browse, build, resolve, and verify model and media catalogs
    Catalog {
        #[command(subcommand)]
        action: CatalogAction,
    },
}
