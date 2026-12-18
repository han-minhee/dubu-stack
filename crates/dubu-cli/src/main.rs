mod bench_cmd;
mod eval;
mod lora_cmd;
mod media;
mod npu_bench;
mod ops;
mod quant_lab;
mod quantize;
mod setup_cmd;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dubu_core::{
    MemoryTopology, NpuCapability, NpuMode, NpuOffloadConfig, NpuVendor, SsdOffloadConfig,
    SsdOffloadMode, StackConfig, UmaMemoryBudget,
};
use dubu_dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_gguf::GgufFile;
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::KvDType;
use dubu_models::{LoadOptions, TransformerWeights};
use dubu_server::{CatalogModel, ServerDefaults, ServerState};

#[derive(Parser)]
#[command(
    name = "dubu",
    about = "DUBU (Distributed Unified Backend for UMA): Rust AI inference optimized for integrated GPUs"
)]
struct Cli {
    /// Compute backend: auto, wgpu, vulkan, dx12, metal, metal-native, hip, cuda, cpu
    #[arg(long, global = true, default_value = "auto")]
    backend: String,
    /// Optional JSON StackConfig file (layered over hardware defaults, before DUBU_* env and CLI flags)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Clone, Debug)]
struct DistArgs {
    /// Distributed mode: none, tp, pp, auto
    #[arg(long, default_value = "none")]
    dist_mode: String,
    /// Total distributed ranks
    #[arg(long, default_value_t = 1)]
    world_size: usize,
    /// This node's rank (0..world_size)
    #[arg(long, default_value_t = 0)]
    rank: usize,
    /// Transport: auto, usb4, usb4-ip, usb4-rdma, tcp
    #[arg(long, default_value = "auto")]
    transport: String,
    /// Path to usb4-rdma daemon Unix socket (Linux)
    #[arg(long)]
    usb4_socket: Option<String>,
    /// Explicit local USB4/Thunderbolt IPv4 address override (or `DUBU_USB4_IP`)
    #[arg(long)]
    usb4_addr: Option<String>,
    /// TCP bootstrap coordinator address (e.g. <host>:<port>)
    #[arg(long, default_value = "127.0.0.1:42100")]
    bootstrap: String,
    /// Collective wire dtype: bf16 or f32
    #[arg(long, default_value = "bf16")]
    wire_dtype: String,
    /// Comma-separated pipeline layer counts per rank (e.g. 30,30) or `auto`
    #[arg(long)]
    layer_split: Option<String>,
    /// Heterogeneous placement policy: balanced, memory, bandwidth
    #[arg(long, default_value = "balanced")]
    hetero_policy: String,
}

impl DistArgs {
    fn to_config(&self) -> Result<DistConfig> {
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
    #[arg(long)]
    ssd_offload: Option<String>,
    /// DRAM hot-row cache budget in MiB for each SSD-offloaded table
    #[arg(long)]
    ssd_cache_mb: Option<u64>,
    /// Parallel worker threads for positional SSD reads and prefetching
    #[arg(long)]
    ssd_io_threads: Option<usize>,
    /// Disable Linux O_DIRECT and use buffered pread + POSIX_FADV_DONTNEED
    #[arg(long, default_value_t = false)]
    no_direct_io: bool,
    /// Optional directory for spilling cold paged KV prefix blocks to SSD
    #[arg(long)]
    kv_spill_dir: Option<PathBuf>,
    /// Maximum SSD spill capacity in MiB for cold paged KV prefix blocks
    #[arg(long)]
    kv_spill_max_mb: Option<u64>,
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

    #[cfg_attr(not(test), allow(dead_code))]
    fn to_config(&self) -> Result<SsdOffloadConfig> {
        let mut cfg = SsdOffloadConfig::default();
        self.apply_to(&mut cfg)?;
        Ok(cfg)
    }
}

#[derive(Args, Clone, Debug)]
struct NpuOffloadArgs {
    /// NPU offload mode: auto, off, draft, prefill, hybrid, eco
    #[arg(long)]
    npu_mode: Option<String>,
    /// Preferred NPU vendor: auto, qualcomm, apple, intel, amd
    #[arg(long)]
    npu_vendor: Option<String>,
    /// Optional small GGUF / shard draft model for heterogeneous speculative decoding
    #[arg(long)]
    npu_draft_model: Option<PathBuf>,
    /// Optional external NPU draft server URL (e.g. http://127.0.0.1:52625)
    #[arg(long)]
    npu_draft_url: Option<String>,
    /// Enable/disable asynchronous background lookahead for external NPU drafting
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "BOOL")]
    npu_async_draft: Option<bool>,
    /// Enable/disable concurrent GPU||NPU split execution on parallel branches / shared experts
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "BOOL")]
    npu_parallel_split: Option<bool>,
    /// Maximum host RAM (MiB) reserved for cached NPU FP16 prefill weights
    #[arg(long)]
    npu_max_ram_mb: Option<u64>,
    /// Number of tail WDDM-overflow layers allowed on NPU
    #[arg(long)]
    npu_overflow_layers: Option<usize>,
    /// Number of speculative draft tokens proposed per step (1..=16)
    #[arg(long)]
    npu_draft_tokens: Option<usize>,
    /// Minimum batch size before NPU prefill offload is considered
    #[arg(long)]
    npu_prefill_min_batch: Option<usize>,
    /// Minimum estimated NPU/GPU speedup ratio required to offload prefill GEMMs (1.0..=5.0)
    #[arg(long)]
    npu_min_speedup: Option<f64>,
    /// Maximum consecutive NPU fallbacks before opening the circuit breaker (0 = disabled)
    #[arg(long)]
    npu_max_fallbacks: Option<u32>,
    /// Optional cache directory for compiled NPU artifacts and calibration
    #[arg(long)]
    npu_cache_dir: Option<PathBuf>,
    /// Maximum persistent NPU cache size in MiB before oldest-entry eviction
    #[arg(long)]
    npu_max_cache_mb: Option<u64>,
    /// Maximum concurrent background NPU compilation/dispatch jobs (1..=8)
    #[arg(long)]
    npu_max_jobs: Option<usize>,
    /// Wait synchronously for NPU compilation instead of serving GPU-first in the background
    #[arg(long, default_value_t = false)]
    npu_wait_compile: bool,
}

impl NpuOffloadArgs {
    fn apply_to(&self, dst: &mut NpuOffloadConfig) -> Result<()> {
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

#[derive(Subcommand)]
enum Commands {
    /// Print detected UMA device, CubeCL properties, and hardware tuning profile
    Info,
    /// Print effective layered StackConfig (hardware defaults -> --config -> DUBU_* env)
    Config {
        /// Emit machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Generate text from a GGUF model
    Run {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(short = 'p', long)]
        prompt: String,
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
        #[arg(long, default_value_t = false)]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false)]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false)]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0)]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long)]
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
    /// Run UMA roofline microbenchmarks (--synthetic) or end-to-end GGUF benchmarks (-m)
    Bench {
        #[arg(short = 'm', long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        synthetic: bool,
        #[arg(long = "npu", default_value_t = false)]
        npu_bench: bool,
        #[arg(long, default_value_t = false)]
        save_calibration: bool,
        #[arg(long, default_value_t = false)]
        quant_lab: bool,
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
        #[arg(long, default_value_t = false)]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false)]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false)]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0)]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long)]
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
    /// Ahead-of-time repack GGUF weights into a zero-copy .dubu-cache file
    Repack {
        #[arg(short = 'm', long)]
        model: PathBuf,
    },
    /// Launch dubu-llm / OpenAI compatible HTTP server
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
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long)]
        ctx: Option<usize>,
        #[arg(long)]
        max_batch: Option<usize>,
        #[arg(long)]
        kv_dtype: Option<String>,
        #[arg(long, default_value_t = false)]
        no_repack: bool,
        /// Start with model unloaded until /models/load is called
        #[arg(long, default_value_t = false)]
        lazy: bool,
        #[arg(long, default_value_t = false)]
        speculative_ngram: bool,
        #[arg(long, default_value_t = false)]
        speculative_mtp: bool,
        #[arg(long, default_value_t = false)]
        speculative_self_draft: bool,
        #[arg(long, default_value_t = 0)]
        speculative_k: usize,
        /// Override active experts-per-token verification budget during speculative MoE drafting
        #[arg(long)]
        moe_spec_expert_budget: Option<usize>,
        /// Preferred live-role generation model ID for /v1/responses and /v1/realtime
        #[arg(long)]
        live_model: Option<String>,
        /// Optional OpenAI-compatible TTS upstream URL for /v1/realtime audio synthesis
        #[arg(long)]
        tts_url: Option<String>,
        /// Optional OpenAI-compatible STT upstream URL for /v1/realtime audio transcription
        #[arg(long)]
        stt_url: Option<String>,
        /// Maximum concurrent inference requests before returning HTTP 503 backpressure
        #[arg(long)]
        max_concurrent: Option<usize>,
        /// Maximum resident catalog models held simultaneously before LRU eviction
        #[arg(long)]
        max_loaded_models: Option<usize>,
        /// Per-request HTTP inference timeout in seconds
        #[arg(long)]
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
    /// Benchmark collective AllReduce latency and bandwidth over usb4-rdma vs tcp
    RdmaBench {
        #[arg(long, default_value_t = 100)]
        iters: usize,
        #[command(flatten)]
        dist: DistArgs,
    },
    /// Quantize and shard a GGUF or HF safetensors model into .dubu-shard files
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
    #[command(visible_alias = "check-deps")]
    Doctor(setup_cmd::DoctorArgs),
    /// Initialize Dubu local config/cache or a Linux appliance workspace
    #[command(visible_alias = "setup")]
    Init(setup_cmd::InitArgs),
    /// Download and verify a GGUF model from Hugging Face or the Dubu catalog
    Pull(setup_cmd::PullArgs),
    /// Manage locally downloaded models and inspect catalog entries
    Models {
        #[command(subcommand)]
        action: Option<setup_cmd::ModelsAction>,
    },
    /// Start serving a pulled or catalog model on the OpenAI-compatible HTTP API
    #[command(visible_alias = "start")]
    Up(setup_cmd::UpArgs),
}

fn parse_kv_dtype(s: &str) -> Result<KvDType> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => Ok(KvDType::F16),
        "q8" | "q8_0" => Ok(KvDType::Q8_0),
        "q4h" | "q4_h" => Ok(KvDType::Q4H),
        "k4v3h" | "k4_v3_h" => Ok(KvDType::K4V3H),
        "k4v2h" | "k4_v2_h" => Ok(KvDType::K4V2H),
        other => anyhow::bail!(
            "unsupported kv-dtype '{other}' (expected f16, q8_0, q4_h, k4_v3_h, or k4_v2_h)"
        ),
    }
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
            let eff_tp = tp
                .or_else(|| parsed_size.and_then(|(_, nodes)| nodes))
                .unwrap_or(2);
            let eff_budget_gb = budget_gb.or_else(|| parsed_size.map(|(gib, _)| gib));
            let eff_recipe = recipe.unwrap_or_else(|| "budget".to_owned());
            return quantize::run_quantize(quantize::QuantizeArgs {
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
            });
        }
        Commands::RdmaBench { iters, dist } => {
            return cmd_rdma_bench(iters, dist.to_config()?);
        }
        Commands::Eval { action } => {
            return eval::run_eval_command(*action, &cli.backend, cli.config.as_deref());
        }
        Commands::Media { action } => {
            return media::run_media_command(*action).await;
        }
        Commands::Ops { action } => {
            return ops::run_ops_command(*action);
        }
        Commands::Lora { action } => {
            return lora_cmd::run_lora_command(*action, &cli.backend);
        }
        Commands::Init(args) => {
            return setup_cmd::run_init(args, &cli.backend);
        }
        Commands::Doctor(args) => {
            return setup_cmd::run_doctor(args, &cli.backend);
        }
        Commands::Pull(args) => {
            return setup_cmd::run_pull(args);
        }
        Commands::Models { action } => {
            return setup_cmd::run_models(action);
        }
        _ => {}
    }

    let prepared_up = match &cli.command {
        Commands::Up(args) => Some(setup_cmd::prepare_up(args)?),
        _ => None,
    };

    let pref = BackendPreference::parse(&cli.backend)?;
    let dev = UmaDevice::init(pref).context("failed to initialize CubeCL UMA device")?;

    match cli.command {
        Commands::Quantize { .. }
        | Commands::RdmaBench { .. }
        | Commands::Eval { .. }
        | Commands::Media { .. }
        | Commands::Ops { .. }
        | Commands::Lora { .. }
        | Commands::Doctor(_)
        | Commands::Init(_)
        | Commands::Pull(_)
        | Commands::Models { .. } => {
            unreachable!()
        }
        Commands::Info => {
            let (stack, npu) = resolve_stack_config(&dev, cli.config.as_deref())?;
            cmd_info(&dev, Some(&stack), Some(&npu))
        }
        Commands::Config { json } => {
            let (stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            cmd_config(&dev, &stack, json)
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
            let kv_dt = resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            cmd_run(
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
        Commands::Bench {
            model,
            synthetic,
            npu_bench: run_npu,
            save_calibration,
            quant_lab,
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
            let model = model.map(|m| setup_cmd::resolve_model_input(&m));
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
            let kv_dt = resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            bench_cmd::cmd_bench(
                dev,
                model,
                synthetic,
                run_npu,
                save_calibration,
                quant_lab,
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
        Commands::Repack { model } => cmd_repack(dev, model),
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
                live_model: live_model.clone(),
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
            if let Some(catalog) = catalog {
                let specs: Vec<CatalogModel> =
                    serde_json::from_reader(std::fs::File::open(&catalog)?)
                        .with_context(|| format!("read server catalog {}", catalog.display()))?;
                let mut ids = std::collections::BTreeSet::new();
                anyhow::ensure!(
                    !specs.is_empty()
                        && specs.iter().all(|spec| {
                            !spec.id.is_empty()
                                && ids.insert(&spec.id)
                                && spec.path.is_file()
                                && spec.max_context_len >= 64
                        }),
                    "server catalog requires unique IDs, staged files and context of at least 64"
                );
                let state = if dist_cfg.mode == ParallelMode::None {
                    anyhow::ensure!(
                        dist_cfg.world_size == 1 && dist_cfg.rank == 0,
                        "local serving requires one rank"
                    );
                    ServerState::with_config(dev, specs, stack).with_defaults(server_defaults)
                } else {
                    anyhow::ensure!(
                        matches!(
                            dist_cfg.mode,
                            ParallelMode::PipelineParallel
                                | ParallelMode::TensorParallel
                                | ParallelMode::Auto
                        ) && dist_cfg.world_size >= 2
                            && dist_cfg.rank == 0
                            && specs.len() == 1,
                        "distributed appliance serving requires rank 0 of a distributed world_size >= 2 cluster and one model"
                    );
                    let spec = specs
                        .into_iter()
                        .next()
                        .context("missing distributed model")?;
                    let engine = Engine::load_dist(
                        dev.clone(),
                        &spec.path,
                        EngineConfig {
                            load_options: LoadOptions {
                                repack_soa: spec.repack_soa,
                                use_cache: true,
                                ssd_offload: spec.ssd_offload.clone(),
                                ..LoadOptions::default()
                            },
                            max_context_len: spec.max_context_len,
                            kv_dtype: spec.kv_dtype,
                            max_batch: spec.max_batch.unwrap_or(stack.engine.default_max_batch),
                            loras: lora_specs.clone(),
                            npu_offload: spec.npu_offload.clone(),
                            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                            moe_spec_expert_budget,
                        },
                        &dist_cfg,
                    )?;
                    ServerState::with_fixed_engine_config(
                        dev,
                        spec,
                        Arc::new(engine),
                        stack,
                        npu_probe,
                    )
                    .with_defaults(server_defaults)
                };
                return dubu_server::serve(Arc::new(state), &format!("{host}:{port}")).await;
            }
            let model = model.context("provide --model or --catalog")?;
            let model = setup_cmd::resolve_model_input(&model);
            let id = model_id.unwrap_or_else(|| {
                model
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("dubu-model")
                    .to_owned()
            });
            let kv_dt = resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            let state = if lazy {
                anyhow::ensure!(
                    dist_cfg.mode == ParallelMode::None && dist_cfg.world_size == 1,
                    "--lazy requires local serving"
                );
                Arc::new(
                    ServerState::with_config(
                        dev,
                        vec![CatalogModel {
                            role: if live_model.as_deref() == Some(id.as_str()) {
                                dubu_server::ModelRole::Live
                            } else {
                                dubu_server::ModelRole::default()
                            },
                            id,
                            path: model,
                            max_context_len: stack.engine.default_context_len,
                            kv_dtype: kv_dt,
                            max_batch: Some(stack.engine.default_max_batch),
                            repack_soa: !no_repack,
                            ssd_offload: stack.ssd.clone(),
                            npu_offload: stack.npu.clone(),
                        }],
                        stack,
                    )
                    .with_defaults(server_defaults),
                )
            } else {
                let engine = Engine::load_dist(
                    dev.clone(),
                    &model,
                    EngineConfig {
                        load_options: LoadOptions {
                            repack_soa: !no_repack,
                            use_cache: true,
                            ssd_offload: stack.ssd.clone(),
                            ..LoadOptions::default()
                        },
                        max_context_len: stack.engine.default_context_len,
                        kv_dtype: kv_dt,
                        max_batch: stack.engine.default_max_batch,
                        loras: lora_specs,
                        npu_offload: stack.npu.clone(),
                        reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                        moe_spec_expert_budget,
                    },
                    &dist_cfg,
                )?;
                if tokio::task::block_in_place(|| run_if_worker_rank(&engine, &dist_cfg))? {
                    return Ok(());
                }
                if engine.model.config.arch == dubu_models::ModelArch::MiniMaxM3 {
                    let warmup_params = GenerateParams {
                        max_tokens: 2,
                        temperature: 0.0,
                        stop_tokens: vec![],
                        ..GenerateParams::default()
                    };
                    let _ = engine.generate_tokens_isolated(&vec![1u32; 128], &warmup_params, None);
                    let warmup_p304 = GenerateParams {
                        max_tokens: 1,
                        temperature: 0.0,
                        stop_tokens: vec![],
                        ..GenerateParams::default()
                    };
                    let _ = engine.generate_tokens_isolated(&vec![1u32; 304], &warmup_p304, None);
                }
                Arc::new(
                    ServerState::with_loaded_engine_config(
                        dev,
                        id,
                        model,
                        Arc::new(engine),
                        stack,
                        npu_probe,
                    )
                    .with_defaults(server_defaults),
                )
            };
            dubu_server::serve(state, &format!("{host}:{port}")).await
        }
        Commands::Up(args) => {
            let prepared = prepared_up.context("missing prepared up configuration")?;
            let (mut stack, npu_probe) = resolve_stack_config(&dev, cli.config.as_deref())?;
            if let Some(c) = args.ctx {
                stack.engine.default_context_len = c;
            }
            if let Some(b) = args.max_batch {
                stack.engine.default_max_batch = b;
            }
            stack.validate()?;
            let kv_dt = resolve_kv_dtype(args.kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            println!("Starting Dubu server:");
            println!("  Model : {}", prepared.model_id);
            println!("  File  : {}", prepared.model_path.display());
            println!("  API   : http://{}:{}/v1", prepared.host, prepared.port);
            println!(
                "  Try   : curl http://{}:{}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}'",
                prepared.host, prepared.port, prepared.model_id
            );
            let server_defaults = ServerDefaults::default();
            let state = if args.lazy {
                Arc::new(
                    ServerState::with_config(
                        dev,
                        vec![CatalogModel {
                            role: dubu_server::ModelRole::default(),
                            id: prepared.model_id,
                            path: prepared.model_path,
                            max_context_len: stack.engine.default_context_len,
                            kv_dtype: kv_dt,
                            max_batch: Some(stack.engine.default_max_batch),
                            repack_soa: !args.no_repack,
                            ssd_offload: stack.ssd.clone(),
                            npu_offload: stack.npu.clone(),
                        }],
                        stack,
                    )
                    .with_defaults(server_defaults),
                )
            } else {
                let engine = Engine::load(
                    dev.clone(),
                    &prepared.model_path,
                    EngineConfig {
                        load_options: LoadOptions {
                            repack_soa: !args.no_repack,
                            use_cache: true,
                            ssd_offload: stack.ssd.clone(),
                            gpu_weight_budget_bytes: None,
                        },
                        max_context_len: stack.engine.default_context_len,
                        kv_dtype: kv_dt,
                        max_batch: stack.engine.default_max_batch,
                        loras: Vec::new(),
                        npu_offload: stack.npu.clone(),
                        reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                        moe_spec_expert_budget: None,
                    },
                )?;
                Arc::new(
                    ServerState::with_loaded_engine_config(
                        dev,
                        prepared.model_id,
                        prepared.model_path,
                        Arc::new(engine),
                        stack,
                        npu_probe,
                    )
                    .with_defaults(server_defaults),
                )
            };
            dubu_server::serve(state, &format!("{}:{}", prepared.host, prepared.port)).await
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
            let kv_dt = resolve_kv_dtype(kv_dtype.as_deref(), stack.engine.prefer_q8_kv)?;
            cmd_worker(dev, model, &stack, kv_dt, !no_repack, dist.to_config()?)
        }
    }
}

pub(crate) fn resolve_stack_config(
    dev: &UmaDevice,
    config_path: Option<&Path>,
) -> Result<(StackConfig, NpuCapability)> {
    let npu = dubu_npu::probe_npu();
    let topo = MemoryTopology::detect();
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let default_cfg = dubu_ops::DubuPaths::resolve().config_path;
    let mut stack = match config_path {
        Some(path) => StackConfig::load_from_file(path)?,
        None if default_cfg.is_file() => StackConfig::load_from_file(&default_cfg)?,
        None => StackConfig::for_hardware_with_topology(&dev.profile, &npu, &topo, cores),
    };
    stack.apply_env()?;
    stack.validate()?;
    Ok((stack, npu))
}

fn resolve_kv_dtype(explicit: Option<&str>, prefer_q8_kv: bool) -> Result<KvDType> {
    match explicit {
        Some(s) => parse_kv_dtype(s),
        None => Ok(if prefer_q8_kv {
            KvDType::Q8_0
        } else {
            KvDType::F16
        }),
    }
}

fn cmd_config(dev: &UmaDevice, stack: &StackConfig, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(stack)?);
        return Ok(());
    }
    let ram = MemoryTopology::detect().total_reported_bytes;
    let plan = dev.compute_plan(ram);
    println!("dubu stack config (resolved)");
    println!("  [platform]");
    println!("    auto_size_tier       : {}", plan.size_profile);
    println!("    decode_kernel        : {:?}", plan.decode_kernel_path);
    println!("    prefill_graph        : {:?}", plan.prefill_graph_path);
    println!("    sync_graph           : {:?}", plan.sync_graph_policy);
    println!("    max_safe_prefill     : {}", plan.max_safe_prefill_batch);
    println!("    auto_kv_fallback     : {}", plan.auto_kv_fallback);
    println!(
        "    prefer_ssd_tables    : {}",
        plan.prefer_ssd_offload_tables
    );
    println!("  [engine]");
    println!(
        "    default_max_batch    : {}",
        stack.engine.default_max_batch
    );
    println!(
        "    default_context_len  : {}",
        stack.engine.default_context_len
    );
    println!("    prefer_q8_kv         : {}", stack.engine.prefer_q8_kv);
    println!(
        "    reserve_ram_fraction : {}",
        stack
            .engine
            .reserve_ram_fraction
            .map_or_else(|| "auto".to_owned(), |f| format!("{f:.3}"))
    );
    println!("  [ssd]");
    println!("    mode                 : {:?}", stack.ssd.mode);
    println!(
        "    dram_cache_mib       : {:.1}",
        stack.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("    io_threads           : {}", stack.ssd.io_threads);
    println!(
        "    kv_spill_max_mib     : {:.1}",
        stack.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("  [npu]");
    println!("    mode                 : {}", stack.npu.mode.as_str());
    println!(
        "    preferred_vendor     : {}",
        stack.npu.preferred_vendor.map_or("auto", |v| v.as_str())
    );
    println!("    draft_tokens         : {}", stack.npu.draft_tokens);
    println!(
        "    draft_max_batch      : {}",
        stack.npu.effective_draft_max_batch()
    );
    println!(
        "    ngram_n              : {}",
        stack.npu.effective_ngram_n()
    );
    println!("    prefill_min_batch    : {}", stack.npu.prefill_min_batch);
    println!("    parallel_split       : {}", stack.npu.parallel_split);
    println!("    async_draft          : {}", stack.npu.async_draft);
    println!(
        "    max_npu_ram_mib      : {}",
        stack.npu.max_npu_ram_bytes.map_or_else(
            || "auto".to_owned(),
            |b| format!("{:.1}", b as f64 / (1024.0 * 1024.0))
        )
    );
    if let Some(ref url) = stack.npu.draft_url {
        println!("    draft_url            : {url}");
    }
    println!(
        "    min_speedup_ratio    : {:.2}",
        stack.npu.effective_min_speedup_ratio()
    );
    println!(
        "    max_fallbacks        : {}",
        stack.npu.max_consecutive_fallbacks
    );
    println!(
        "    max_cache_mib        : {:.1}",
        stack.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "    max_concurrent_jobs  : {}",
        stack.npu.effective_max_concurrent_jobs()
    );
    println!("  [server]");
    println!(
        "    max_concurrent_reqs  : {}",
        stack.server.max_concurrent_requests
    );
    println!(
        "    max_loaded_models    : {}",
        stack.server.max_loaded_models
    );
    println!("    max_body_bytes       : {}", stack.server.max_body_bytes);
    println!(
        "    request_timeout_secs : {}",
        stack.server.request_timeout_secs
    );
    println!(
        "    default_max_tokens   : {}",
        stack.server.default_max_tokens
    );
    Ok(())
}

pub(crate) fn cmd_info(
    dev: &UmaDevice,
    stack: Option<&StackConfig>,
    npu_override: Option<&NpuCapability>,
) -> Result<()> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let p = &dev.profile;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = UmaMemoryBudget::for_topology(&topo);
    let plan = dev.compute_plan(ram);
    println!("dubu-engine device info");
    println!("  Adapter          : {}", p.name);
    println!("  Fingerprint      : {}", dev.fingerprint);
    println!("  Backend          : {}", p.backend_name);
    println!("  Target family    : {:?}", p.family);
    println!("  Unified memory   : {}", p.unified_memory);
    println!("  Auto size tier   : {}", plan.size_profile);
    println!("  Decode kernel    : {:?}", plan.decode_kernel_path);
    println!("  Prefill graph    : {:?}", plan.prefill_graph_path);
    println!("  Sync graph       : {:?}", plan.sync_graph_policy);
    println!("  Safe max batch   : {}", plan.max_safe_prefill_batch);
    println!(
        "  Tensor chunk cap : {:.2} GiB",
        plan.chunk_tensors_above_bytes as f64 / GIB_F
    );
    println!(
        "  Device heap cap  : {}",
        plan.device_local_heap_cap_bytes.map_or_else(
            || "none (full UMA)".to_owned(),
            |b| format!("{:.2} GiB", b as f64 / GIB_F)
        )
    );
    println!(
        "  Auto KV fallback : {} (prefer_ssd_tables={})",
        plan.auto_kv_fallback, plan.prefer_ssd_offload_tables
    );
    println!(
        "  Plane / subgroup : {}..{}",
        dev.plane_size_min, p.plane_dim
    );
    println!("  Shared memory    : {} bytes", p.max_shared_mem_bytes);
    println!("  FP16 shader ALU  : {}", dev.supports_f16);
    println!("  WMMA / CMMA f16  : {}", dev.supports_cmma_f16_f32);
    println!("  WMMA / CMMA8 f16 : {}", dev.supports_cmma8_f16_f32);
    println!("  WMMA / CMMA bf16 : {}", dev.supports_cmma_bf16_f32);
    println!("  WMMA / CMMA i8   : {}", dev.supports_cmma_i8_i32);
    println!("  Native DP4A      : {}", dev.supports_native_dp4a);
    println!(
        "  Max buffer alloc : {:.2} GiB",
        dev.max_alloc_bytes as f64 / GIB_F
    );
    println!("  Peak est. BW     : {:.1} GB/s", p.estimated_bandwidth_gbs);
    println!(
        "  LLC / MALL est.  : {:.1} MiB",
        p.last_level_cache_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Detected sys RAM : {:.2} GiB (allocatable {:.2} GiB, reserve {:.2} GiB)",
        ram as f64 / GIB_F,
        budget.allocatable_bytes() as f64 / GIB_F,
        budget.reserve_bytes as f64 / GIB_F,
    );
    println!(
        "  Tuning knobs     : dense_gemv_max_batch={}, q4k_ksplit={}, kv_row_pad={}B, prefer_q8_kv={}",
        p.dense_gemv_max_batch, p.q4k_ksplit, p.kv_row_pad_bytes, p.prefer_q8_kv
    );
    if let Some(wddm) = dubu_core::WindowsWddmMemoryInfo::detect() {
        let vk_cap = wddm.effective_gpu_heap_cap_bytes(&p.backend_name);
        let overflow = wddm.overflow_host_ram_budget_bytes(&p.backend_name);
        println!("dubu-core Windows WDDM memory");
        println!(
            "  Physical RAM     : {:.2} GiB total, {:.2} GiB free",
            wddm.total_phys_bytes as f64 / GIB_F,
            wddm.avail_phys_bytes as f64 / GIB_F,
        );
        println!(
            "  DXGI Shared/Budg : {:.2} GiB shared, {:.2} GiB local budget",
            wddm.dxgi_shared_system_bytes as f64 / GIB_F,
            wddm.dxgi_local_budget_bytes as f64 / GIB_F,
        );
        println!(
            "  Vulkan heap cap  : {} (effective {:.2} GiB, +{:.2} GiB Host-RAM overflow)",
            wddm.vulkan_device_local_heap_bytes.map_or_else(
                || "none".to_owned(),
                |b| format!("{:.2} GiB", b as f64 / GIB_F)
            ),
            vk_cap as f64 / GIB_F,
            overflow as f64 / GIB_F,
        );
        println!(
            "  dxgmms2 override : LimitPct={}, recommended {}% (dubu ops wddm-memory)",
            wddm.registry_commit_limit_pct
                .map_or_else(|| "<unset>".to_owned(), |v| format!("{v}%")),
            wddm.recommended_commit_limit_pct(),
        );
    }
    println!("dubu-core memory topology ({})", topo.source);
    if topo.channels.is_empty() {
        println!("  Channels         : unknown (symmetric UMA fallback)");
    } else {
        let ch_desc: Vec<String> = topo
            .channels
            .iter()
            .map(|c| {
                if c.speed_mts > 0 {
                    format!(
                        "{}: {:.1} GiB @ {} MT/s",
                        c.channel_key,
                        c.capacity_bytes as f64 / GIB_F,
                        c.speed_mts
                    )
                } else {
                    format!(
                        "{}: {:.1} GiB",
                        c.channel_key,
                        c.capacity_bytes as f64 / GIB_F
                    )
                }
            })
            .collect();
        println!(
            "  Channels ({})     : {}",
            topo.populated_channels,
            ch_desc.join(", ")
        );
    }
    if topo.is_asymmetrical {
        println!(
            "  Layout mode      : Asymmetrical (Flex Mode): {:.2} GiB fast interleaved ({:.1} GB/s) + {:.2} GiB slow tail ({:.1} GB/s)",
            topo.fast_interleaved_bytes as f64 / GIB_F,
            topo.peak_interleaved_bandwidth_gbs,
            topo.slow_tail_bytes as f64 / GIB_F,
            topo.peak_tail_bandwidth_gbs,
        );
        println!(
            "  Fast zone usable : {:.2} GiB (after OS headroom); SSD Auto bounds host tables to fast zone",
            topo.fast_zone_allocatable_bytes(budget.reserve_bytes) as f64 / GIB_F,
        );
    } else if topo.peak_interleaved_bandwidth_gbs > 0.0 {
        println!(
            "  Layout mode      : Symmetric {}-channel ({:.1} GB/s peak)",
            topo.populated_channels, topo.peak_interleaved_bandwidth_gbs
        );
    } else {
        println!("  Layout mode      : Symmetric");
    }
    let probed;
    let npu = match npu_override {
        Some(n) => n,
        None => {
            probed = dubu_npu::probe_npu();
            &probed
        }
    };
    println!("dubu-npu probe");
    println!("  Available        : {}", npu.available);
    println!("  Vendor           : {:?}", npu.vendor);
    println!("  Backend          : {:?}", npu.backend);
    println!("  Device           : {}", npu.device_name);
    println!("  Architecture     : {}", npu.arch_id);
    println!("  Est. peak TOPS   : {:.1}", npu.estimated_tops);
    println!("  Zero-copy UMA    : {:?}", npu.zero_copy);
    if let Some(ref rt) = npu.runtime_path {
        println!("  Runtime path     : {}", rt.display());
    }
    if let Some(ref reason) = npu.unavailable_reason {
        println!("  Note             : {reason}");
    }
    let npu_deps = dubu_npu::check_npu_dependencies();
    println!(
        "dubu-npu dependencies (ready={})",
        if npu_deps.ready { "yes" } else { "no" }
    );
    for check in &npu_deps.checks {
        println!(
            "  [{}] {}: {}",
            check.status.as_str(),
            check.name,
            check.detail
        );
        if let Some(ref hint) = check.hint {
            println!("         fix: {hint}");
        }
    }
    let usb4_ifaces = dubu_dist::net::discover_usb4_interfaces();
    println!("dubu-dist usb4 / network");
    println!(
        "  Host             : {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    if usb4_ifaces.is_empty() {
        println!(
            "  USB4-IP links    : none detected (use --usb4-addr or DUBU_USB4_IP to override)"
        );
    } else {
        for iface in &usb4_ifaces {
            println!(
                "  USB4-IP link     : {} ({}) ip={} mtu={} speed={:.1} Gbps [{}]",
                iface.name,
                iface.description,
                iface.ipv4,
                iface.mtu,
                iface.link_speed_gbps,
                iface.kind.as_str()
            );
            if let Some(ref adv) = iface.advisory {
                println!("  Advisory         : {adv}");
            }
        }
    }
    if let Some(cfg) = stack {
        println!("dubu stack defaults");
        println!(
            "  Engine           : max_batch={}, ctx={}, kv={}, reserve_ram={}",
            cfg.engine.default_max_batch,
            cfg.engine.default_context_len,
            if cfg.engine.prefer_q8_kv {
                "q8_0"
            } else {
                "f16"
            },
            cfg.engine
                .reserve_ram_fraction
                .map_or_else(|| "auto".to_owned(), |f| format!("{:.0}%", f * 100.0))
        );
        println!(
            "  NPU              : mode={}, draft_tokens={}, prefill_min_batch={}, parallel_split={}, max_cache={:.0} MiB",
            cfg.npu.mode.as_str(),
            cfg.npu.draft_tokens,
            cfg.npu.prefill_min_batch,
            cfg.npu.parallel_split,
            cfg.npu.max_cache_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  SSD              : mode={:?}, cache={:.0} MiB, threads={}, spill={:.0} MiB",
            cfg.ssd.mode,
            cfg.ssd.dram_cache_bytes as f64 / (1024.0 * 1024.0),
            cfg.ssd.io_threads,
            cfg.ssd.kv_spill_max_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Server           : max_concurrent={}, max_loaded_models={}, timeout={}s",
            cfg.server.max_concurrent_requests,
            cfg.server.max_loaded_models,
            cfg.server.request_timeout_secs
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    dev: UmaDevice,
    model_path: PathBuf,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    stack: &StackConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    speculative_ngram: bool,
    speculative_mtp: bool,
    speculative_self_draft: bool,
    speculative_k: usize,
    moe_spec_expert_budget: Option<usize>,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
) -> Result<()> {
    let t_load = Instant::now();
    let engine = Engine::load_dist(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                use_cache: true,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype,
            max_batch: stack.engine.default_max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget,
        },
        &dist_cfg,
    )?;
    if run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let params = GenerateParams {
        max_tokens,
        temperature,
        speculative_ngram,
        speculative_mtp,
        speculative_self_draft,
        speculative_draft_k: speculative_k,
        moe_spec_expert_budget,
        ..GenerateParams::default()
    };
    let (text, _ids, stats) = engine.generate_text(prompt, &params)?;
    let _ = engine.shutdown_workers();
    println!("{text}");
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
    if let Some(st) = engine.ssd_offload_stats() {
        eprintln!(
            "ssd offload: table {:.2} GiB, dram cache {:.1} MiB, hit {:.1}% (hits={}, misses={}, dedup={}), reads={} ({:.2} MiB), direct_io={}, stall={:.2}ms, backend={:?}",
            st.ssd_table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            st.dram_cache_bytes as f64 / (1024.0 * 1024.0),
            st.hit_rate() * 100.0,
            st.cache_hits,
            st.cache_misses,
            st.batch_dedup_hits,
            st.ssd_reads,
            st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
            st.direct_io_active,
            st.ssd_stall_us as f64 / 1000.0,
            st.ssd_backend,
        );
    }
    let kv_st = engine.kv_offload_stats();
    if kv_st.ssd_spills > 0 || kv_st.ssd_restores > 0 {
        eprintln!(
            "kv spill: evictions={}, spills={} ({:.2} MiB), restores={} ({:.2} MiB, batches={}, inflight_hits={}), direct_io={}",
            kv_st.prefix_evictions,
            kv_st.ssd_spills,
            kv_st.ssd_bytes_written as f64 / (1024.0 * 1024.0),
            kv_st.ssd_restores,
            kv_st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
            kv_st.ssd_batch_restores,
            kv_st.ssd_inflight_hits,
            kv_st.ssd_direct_io_active,
        );
    }
    if stats.allreduce_calls > 0 || stats.comm_ms > 0.0 {
        eprintln!(
            "dist comm: {:.2} ms | allreduce: {} | rdma tx/rx: {:.2} / {:.2} MiB",
            stats.comm_ms,
            stats.allreduce_calls,
            stats.rdma_tx_bytes as f64 / (1024.0 * 1024.0),
            stats.rdma_rx_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    if let Some(ref npu) = stats.npu
        && (npu.gemm_ops_offloaded > 0
            || npu.prefill_chunks_offloaded > 0
            || npu.draft_steps > 0
            || npu.fallback_count > 0)
    {
        eprintln!(
            "npu offload: backend={} mode={} gemm_ops={} concurrent={} shared_exp={} prefill_chunks={} ({:.2} ms) draft={}/{} ({:.2} ms) fallbacks={}",
            npu.backend,
            npu.mode.as_str(),
            npu.gemm_ops_offloaded,
            npu.concurrent_branch_ops,
            npu.shared_expert_ops,
            npu.prefill_chunks_offloaded,
            npu.prefill_ms,
            npu.draft_tokens_accepted,
            npu.draft_tokens_proposed,
            npu.draft_ms,
            npu.fallback_count,
        );
    }
    Ok(())
}

pub(crate) fn run_if_worker_rank(engine: &Engine, dist_cfg: &DistConfig) -> Result<bool> {
    if dist_cfg.mode != ParallelMode::None && dist_cfg.world_size > 1 && dist_cfg.rank > 0 {
        eprintln!(
            "uma worker rank {}/{} ready (GPU resident: {:.2} MiB)",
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
fn cmd_worker(
    dev: UmaDevice,
    model_path: PathBuf,
    stack: &StackConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    dist_cfg: DistConfig,
) -> Result<()> {
    let engine = Engine::load_dist(
        dev.clone(),
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                use_cache: true,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype,
            max_batch: stack.engine.default_max_batch,
            npu_offload: stack.npu.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            ..EngineConfig::default()
        },
        &dist_cfg,
    )?;
    eprintln!(
        "uma worker rank {}/{} ready (GPU resident: {:.2} MiB)",
        dist_cfg.rank,
        dist_cfg.world_size,
        engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
    );
    engine.run_worker_loop()?;
    Ok(())
}

fn cmd_rdma_bench(iters: usize, mut dist_cfg: DistConfig) -> Result<()> {
    if dist_cfg.world_size >= 2 && dist_cfg.mode == ParallelMode::None {
        dist_cfg.mode = ParallelMode::Auto;
    }
    let usb4_ifaces =
        dubu_dist::net::discover_usb4_interfaces_with_override(dist_cfg.usb4_addr.as_deref());
    let node_name = dubu_dist::net::local_hostname(&format!("rank-{}", dist_cfg.rank));
    let local_cap = dubu_dist::NodeCapability {
        node_name,
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        has_usb4_ip: !usb4_ifaces.is_empty(),
        usb4_link_gbps: usb4_ifaces
            .iter()
            .map(|i| i.link_speed_gbps)
            .fold(0.0f64, f64::max),
        ..dubu_dist::NodeCapability::default()
    };
    let comm = dubu_dist::init_comm_with_capability(&dist_cfg, Some(local_cap))?
        .context("rdma-bench requires --world-size >= 2")?;
    if comm.rank() == 0 {
        println!(
            "=== Cluster Links (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for (r, cap) in comm.peer_capabilities().iter().enumerate() {
            println!(
                "  rank {r}: {} [{}/{}] usb4_rdma={} usb4_ip={} ({:.1} Gbps)",
                cap.node_name,
                if cap.os.is_empty() {
                    "?"
                } else {
                    cap.os.as_str()
                },
                if cap.arch.is_empty() {
                    "?"
                } else {
                    cap.arch.as_str()
                },
                cap.has_usb4_rdma,
                cap.has_usb4_ip,
                cap.usb4_link_gbps
            );
        }
        for link in comm.peer_links() {
            println!(
                "  link -> peer {}: kind={} {} -> {} (stripes={}, speed={:.1} Gbps)",
                link.peer_rank,
                link.kind.as_str(),
                link.local_addr,
                link.remote_addr,
                link.stripes,
                link.link_speed_gbps
            );
        }
    }
    let rows = dubu_dist::bench_allreduce(
        &*comm,
        &[3072, 6144, 32768, 262144, 1_572_864, 4_194_304],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== AllReduce Benchmark (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for r in rows {
            println!(
                "  elems={:<8} wire={:>9} B | p50={:8.1} us | p95={:8.1} us | bw={:6.2} GB/s",
                r.elems, r.wire_bytes, r.p50_us, r.p95_us, r.bw_gbs
            );
        }
    }
    let raw_rows = dubu_dist::bench_raw_exchange(
        &*comm,
        &[6144, 20480, 65536, 262144, 1_048_576, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== Raw BF16 Full-Duplex Exchange Benchmark (TP wire primitive, transport={}) ===",
            comm.transport_name()
        );
        for r in raw_rows {
            println!(
                "  bytes={:>9} B | p50={:8.1} us | p95={:8.1} us | bidir_bw={:6.2} GB/s",
                r.bytes, r.p50_us, r.p95_us, r.bidir_bw_gbs
            );
        }
    }
    let p2p_rows = dubu_dist::bench_p2p_activations(
        &*comm,
        &[64, 8192, 16384, 262144, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== P2P Activation Benchmark (rank 0 <-> rank 1, transport={}) ===",
            comm.transport_name()
        );
        for r in p2p_rows {
            println!(
                "  bytes={:>9} B | half_rtt p50={:8.1} us p95={:8.1} us | 0->1={:5.2} GB/s | 1->0={:5.2} GB/s",
                r.bytes, r.half_rtt_us, r.p95_half_rtt_us, r.fwd_bw_gbs, r.rev_bw_gbs
            );
        }
    }
    comm.barrier()?;
    Ok(())
}

fn cmd_repack(dev: UmaDevice, model_path: PathBuf) -> Result<()> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path)?;
    let cfg = dubu_models::ModelConfig::from_gguf(&gguf)?;
    let weights = TransformerWeights::load(
        &dev,
        &gguf,
        &cfg,
        &LoadOptions {
            repack_soa: true,
            use_cache: true,
            ..LoadOptions::default()
        },
    )?;
    println!(
        "Repacked {:?} ({} layers, {:.2} MiB GPU resident) in {:.2} s",
        cfg.arch,
        cfg.n_layers,
        weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod launch_tests;
