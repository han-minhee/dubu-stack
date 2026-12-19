use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dubu_core::{NpuMode, NpuOffloadConfig, NpuVendor, SsdOffloadConfig, SsdOffloadMode};
use dubu_dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_ops::{DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT};

use crate::{chat_cmd, eval, lora_cmd, media, ops, output, setup_cmd};

const AFTER_HELP: &str = "\
Quick start:
  dubu                        Open the interactive TUI (in a terminal)
  dubu status                 Show live server, active models, and hardware
  dubu models recommend       Rank models for this machine's memory & bandwidth
  dubu pull qwen3-0.6b        Download the fast verified starter model
  dubu up                     Serve your default model on http://0.0.0.0:13828/v1
  dubu chat                   Stream a conversation with a running server
  dubu run \"Hello!\"           Generate text once using your default model
";

#[derive(Parser)]
#[command(
    name = "dubu",
    version,
    about = "DUBU (Distributed Unified Backend for UMA): Rust AI inference optimized for integrated GPUs",
    styles = output::clap_styles(),
    after_help = AFTER_HELP,
)]
pub(crate) struct Cli {
    /// Compute backend: auto, wgpu, vulkan, dx12, metal, metal-native, hip, cuda, cpu
    #[arg(long, global = true, default_value = "auto")]
    pub backend: String,
    /// Optional JSON StackConfig file (layered over hardware defaults, before DUBU_* env and CLI flags)
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Commands>,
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
    /// Explicit local USB4/Thunderbolt IPv4 address override (or `DUBU_USB4_IP`)
    #[arg(long, help_heading = "Distributed Cluster")]
    pub usb4_addr: Option<String>,
    /// TCP bootstrap coordinator address (e.g. <host>:<port>)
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

    #[cfg(test)]
    pub(crate) fn to_config(&self) -> Result<SsdOffloadConfig> {
        let mut cfg = SsdOffloadConfig::default();
        self.apply_to(&mut cfg)?;
        Ok(cfg)
    }
}

#[derive(Args, Clone, Debug)]
pub(crate) struct NpuOffloadArgs {
    /// NPU offload mode: auto, off, draft, prefill, hybrid, eco
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_mode: Option<String>,
    /// Preferred NPU vendor: auto, qualcomm, apple, intel, amd
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_vendor: Option<String>,
    /// Optional small GGUF / shard draft model for heterogeneous speculative decoding
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_draft_model: Option<PathBuf>,
    /// Optional external NPU draft server URL (e.g. http://127.0.0.1:52625)
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_draft_url: Option<String>,
    /// Enable/disable asynchronous background lookahead for external NPU drafting
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        value_name = "BOOL",
        help_heading = "NPU Offload"
    )]
    pub npu_async_draft: Option<bool>,
    /// Enable/disable concurrent GPU||NPU split execution on parallel branches / shared experts
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        value_name = "BOOL",
        help_heading = "NPU Offload"
    )]
    pub npu_parallel_split: Option<bool>,
    /// Maximum host RAM (MiB) reserved for cached NPU FP16 prefill weights
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_max_ram_mb: Option<u64>,
    /// Number of tail WDDM-overflow layers allowed on NPU
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_overflow_layers: Option<usize>,
    /// Number of speculative draft tokens proposed per step (1..=16)
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_draft_tokens: Option<usize>,
    /// Minimum batch size before NPU prefill offload is considered
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_prefill_min_batch: Option<usize>,
    /// Minimum estimated NPU/GPU speedup ratio required to offload prefill GEMMs (1.0..=5.0)
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_min_speedup: Option<f64>,
    /// Maximum consecutive NPU fallbacks before opening the circuit breaker (0 = disabled)
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_max_fallbacks: Option<u32>,
    /// Optional cache directory for compiled NPU artifacts and calibration
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_cache_dir: Option<PathBuf>,
    /// Maximum persistent NPU cache size in MiB before oldest-entry eviction
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_max_cache_mb: Option<u64>,
    /// Maximum concurrent background NPU compilation/dispatch jobs (1..=8)
    #[arg(long, help_heading = "NPU Offload")]
    pub npu_max_jobs: Option<usize>,
    /// Wait synchronously for NPU compilation instead of serving GPU-first in the background
    #[arg(long, default_value_t = false, help_heading = "NPU Offload")]
    pub npu_wait_compile: bool,
}

impl NpuOffloadArgs {
    pub(crate) fn apply_to(&self, dst: &mut NpuOffloadConfig) -> Result<()> {
        if let Some(ref mode) = self.npu_mode {
            dst.mode = NpuMode::parse(mode)?;
        }
        if let Some(ref vendor) = self.npu_vendor {
            dst.preferred_vendor = NpuVendor::parse(vendor)?;
        }
        if let Some(ref path) = self.npu_draft_model {
            dst.draft_model = Some(path.clone());
        }
        if let Some(ref url) = self.npu_draft_url {
            dst.draft_url = Some(url.clone());
        }
        if let Some(v) = self.npu_async_draft {
            dst.async_draft = v;
        }
        if let Some(v) = self.npu_parallel_split {
            dst.parallel_split = v;
        }
        if let Some(mb) = self.npu_max_ram_mb {
            dst.max_npu_ram_bytes = Some(mb.saturating_mul(1024 * 1024));
        }
        if let Some(n) = self.npu_overflow_layers {
            dst.wddm_overflow_layers = Some(n);
        }
        if let Some(tokens) = self.npu_draft_tokens {
            dst.draft_tokens = tokens.clamp(1, 16);
        }
        if let Some(min_b) = self.npu_prefill_min_batch {
            dst.prefill_min_batch = min_b.max(16);
        }
        if let Some(ratio) = self.npu_min_speedup {
            dst.min_speedup_ratio = ratio.clamp(1.0, 5.0);
        }
        if let Some(max_fb) = self.npu_max_fallbacks {
            dst.max_consecutive_fallbacks = max_fb;
        }
        if let Some(ref dir) = self.npu_cache_dir {
            dst.cache_dir = Some(dir.clone());
        }
        if let Some(mb) = self.npu_max_cache_mb {
            dst.max_cache_bytes = mb.saturating_mul(1024 * 1024);
        }
        if let Some(jobs) = self.npu_max_jobs {
            dst.max_concurrent_jobs = jobs.clamp(1, 8);
        }
        if self.npu_wait_compile {
            dst.wait_compile = true;
        }
        Ok(())
    }
}

#[derive(Subcommand, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum BenchAction {
    /// End-to-end GGUF or .dubu model inference benchmark
    Model {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long, default_value_t = false)]
        profile: bool,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        max_batch: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = 1)]
        batch_decode: usize,
        #[arg(long)]
        prompt_len: Option<usize>,
        #[arg(long)]
        gen_len: Option<usize>,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0, help_heading = "Speculative Decoding")]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long, help_heading = "Speculative Decoding")]
        moe_spec_expert_budget: Option<usize>,
        #[command(flatten)]
        dist: DistArgs,
        #[command(flatten)]
        ssd: SsdOffloadArgs,
        #[command(flatten)]
        lora: lora_cmd::LoraCliArgs,
        #[command(flatten)]
        npu: NpuOffloadArgs,
    },
    /// Synthetic UMA roofline microbenchmarks
    Synthetic {
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        save_calibration: bool,
    },
    /// NPU offload microbenchmarks and optional calibration save
    Npu {
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        save_calibration: bool,
        #[command(flatten)]
        npu: NpuOffloadArgs,
    },
    /// Quantized kernel microbenchmark lab
    QuantLab {
        #[arg(long, default_value_t = 20)]
        iters: usize,
    },
    /// Benchmark collective AllReduce latency and bandwidth over usb4-rdma vs tcp
    Rdma {
        #[arg(long, default_value_t = 100)]
        iters: usize,
        #[command(flatten)]
        dist: DistArgs,
    },
}

#[derive(Subcommand)]
pub(crate) enum Commands {
    /// Launch the interactive Dubu TUI dashboard and chat
    Tui {
        /// Optional running Dubu server URL (defaults to DUBU_URL, dubu.json, or http://127.0.0.1:13828)
        #[arg(long)]
        url: Option<String>,
        /// Optional local catalog directory override
        #[arg(long)]
        catalog_dir: Option<PathBuf>,
        /// Optional Hugging Face catalog repository override (defaults to DUBU_HF_REPO, dubu.json, or dubu-stack/catalog)
        #[arg(long)]
        hf_repo: Option<String>,
    },
    /// Show live server status, active models, hardware fit, and workspace state
    Status {
        /// Optional running Dubu server URL override
        #[arg(long)]
        url: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Interactive streaming chat against a running Dubu server
    Chat(chat_cmd::ChatArgs),
    /// Print detected UMA device, CubeCL properties, and hardware tuning profile
    Info {
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print effective layered StackConfig (hardware defaults -> --config -> DUBU_* env)
    Config {
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Generate text from a GGUF, .dubu, or installed model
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
        max_batch: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0, help_heading = "Speculative Decoding")]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long, help_heading = "Speculative Decoding")]
        moe_spec_expert_budget: Option<usize>,
        #[command(flatten)]
        dist: DistArgs,
        #[command(flatten)]
        ssd: SsdOffloadArgs,
        #[command(flatten)]
        lora: lora_cmd::LoraCliArgs,
        #[command(flatten)]
        npu: NpuOffloadArgs,
    },
    /// Run UMA roofline, model, NPU, quant-lab, or RDMA collective benchmarks
    Bench {
        #[command(subcommand)]
        action: Box<BenchAction>,
    },
    /// Ahead-of-time repack GGUF weights into a zero-copy .dubu-cache file
    Repack {
        #[arg(short = 'm', long)]
        model: PathBuf,
    },
    /// Launch Dubu OpenAI-compatible HTTP server
    Serve {
        #[arg(
            short = 'm',
            long,
            required_unless_present = "catalog",
            conflicts_with = "catalog"
        )]
        model: Option<PathBuf>,
        /// JSON array of staged model entries used by the appliance
        #[arg(long, conflicts_with_all = ["model_id", "lazy"])]
        catalog: Option<PathBuf>,
        #[arg(long, requires = "model")]
        model_id: Option<String>,
        #[arg(long, default_value = DEFAULT_SERVER_HOST)]
        host: String,
        #[arg(long, default_value_t = DEFAULT_SERVER_PORT)]
        port: u16,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        max_batch: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        /// Start with model unloaded until /v1/models/load is called
        #[arg(long, default_value_t = false)]
        lazy: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false, help_heading = "Speculative Decoding")]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0, help_heading = "Speculative Decoding")]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long, help_heading = "Speculative Decoding")]
        moe_spec_expert_budget: Option<usize>,
        /// Preferred live-role generation model ID for /v1/responses and /v1/realtime
        #[arg(long, help_heading = "Server & Realtime")]
        live_model: Option<String>,
        /// Optional OpenAI-compatible TTS upstream URL for /v1/realtime audio synthesis
        #[arg(long, help_heading = "Server & Realtime")]
        tts_url: Option<String>,
        /// Optional OpenAI-compatible STT upstream URL for /v1/realtime audio transcription
        #[arg(long, help_heading = "Server & Realtime")]
        stt_url: Option<String>,
        /// Maximum concurrent inference requests before returning HTTP 503 backpressure
        #[arg(long, help_heading = "Server & Realtime")]
        max_concurrent: Option<usize>,
        /// Maximum resident catalog models held simultaneously before LRU eviction
        #[arg(long, help_heading = "Server & Realtime")]
        max_loaded_models: Option<usize>,
        /// Per-request HTTP inference timeout in seconds
        #[arg(long, help_heading = "Server & Realtime")]
        request_timeout: Option<u64>,
        #[command(flatten)]
        dist: DistArgs,
        #[command(flatten)]
        ssd: SsdOffloadArgs,
        #[command(flatten)]
        lora: lora_cmd::LoraCliArgs,
        #[command(flatten)]
        npu: NpuOffloadArgs,
    },
    /// Run lockstep distributed worker node (rank > 0)
    Worker {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        max_batch: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        #[command(flatten)]
        dist: DistArgs,
        #[command(flatten)]
        ssd: SsdOffloadArgs,
        #[command(flatten)]
        npu: NpuOffloadArgs,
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
        /// Hard LLM memory roof per node in GiB (weights + KV + scratch) for --recipe budget (defaults to detected allocatable RAM)
        #[arg(long)]
        budget_gb: Option<f64>,
        /// Target workload for `--recipe budget`: reasoning, code, json-tools, general, knowledge
        #[arg(long, default_value = "general")]
        workload: String,
        /// Target context length for `--recipe budget` KV cache sizing
        #[arg(long)]
        ctx: Option<usize>,
        /// Target concurrent batch size for `--recipe budget` KV cache sizing
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Optional pretraining token-to-parameter ratio (D/N) for overtraining fragility warnings
        #[arg(long)]
        d_over_n: Option<f64>,
        /// Enable second-order BlockLDLQ error-feedback solver with E2E-QP scale polish
        #[arg(long, default_value_t = false)]
        block_ldlq: bool,
        /// Enable standalone E2E-QP end-to-end scale refinement pass
        #[arg(long, default_value_t = false)]
        e2e_qp: bool,
    },
    /// 4-tier performance, quantization fidelity, behavioral & Pareto benchmark pipeline
    Eval {
        #[command(subcommand)]
        action: Box<eval::EvalAction>,
    },
    /// ComfyUI media gateway and model lock verification
    Media {
        #[command(subcommand)]
        action: Box<media::MediaAction>,
    },
    /// Catalog, Heretic study prep, and release readiness operations
    Ops {
        #[command(subcommand)]
        action: Box<ops::OpsAction>,
    },
    /// LoRA adapter synthetic generation and optimization sweeps
    Lora {
        #[command(subcommand)]
        action: Box<lora_cmd::LoraAction>,
    },
    /// Print backend, NPU runtime, USB4, and workspace dependency checks
    Doctor(setup_cmd::DoctorArgs),
    /// Initialize Dubu local config/cache or a Linux appliance workspace
    Init(setup_cmd::InitArgs),
    /// Download and verify a GGUF or .dubu model from Hugging Face or the Dubu catalog
    Pull(setup_cmd::PullArgs),
    /// Manage locally downloaded models, recommendations, and catalog entries
    Models {
        #[command(subcommand)]
        action: Option<setup_cmd::ModelsAction>,
    },
    /// Start serving a pulled or catalog model on the OpenAI-compatible HTTP API
    Up(setup_cmd::UpArgs),
    /// Generate shell completion scripts (bash, zsh, fish, powershell)
    Completion {
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}
