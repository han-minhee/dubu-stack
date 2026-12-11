mod eval;
mod lora_cmd;
mod media;
mod ops;
mod quantize;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dubu_core::{
    DType, HardwareCalibration, MemoryTopology, NpuCapability, NpuMode, NpuOffloadConfig,
    NpuVendor, SsdOffloadConfig, SsdOffloadMode, StackConfig, UmaMemoryBudget, dequantize_q4_k_row,
    dequantize_q8_0_row, quantize_q4_k_row, quantize_q8_0_row, repack_q4_k, repack_q8_0,
};
use dubu_dist::{DistConfig, HeteroPolicy, ParallelMode, TransportKind, WireDType};
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    BackendPreference, UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer,
    norm, shortconv, uma_quant_kernels,
};
use dubu_kv::KvDType;
use dubu_models::{LoadOptions, TransformerWeights};
use dubu_server::{CatalogModel, ServerDefaults, ServerState};

#[derive(Parser)]
#[command(
    name = "dubu",
    about = "Dubu: Pure Rust Unified Memory Architecture AI inference & media stack"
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
    /// Transport: auto, usb4, tcp
    #[arg(long, default_value = "auto")]
    transport: String,
    /// Path to usb4-rdma daemon Unix socket
    #[arg(long)]
    usb4_socket: Option<String>,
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
    /// Quantize and shard a GGUF or HF safetensors model into .dubu-shard v2 files
    Quantize {
        #[arg(short = 'i', long)]
        input: PathBuf,
        #[arg(long)]
        imatrix: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        tp: usize,
        #[arg(long)]
        recipe: Option<String>,
        #[arg(short = 'o', long, default_value = ".")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        analyze: bool,
        /// Per-node memory budget in GiB for `--recipe budget` (defaults to host RAM if omitted)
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
}

fn parse_kv_dtype(s: &str) -> Result<KvDType> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => Ok(KvDType::F16),
        "q8" | "q8_0" => Ok(KvDType::Q8_0),
        "q4h" | "q4_h" => Ok(KvDType::Q4H),
        other => anyhow::bail!("unsupported kv-dtype '{other}' (expected f16, q8_0, or q4_h)"),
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
            output_dir,
            threads,
            analyze,
            budget_gb,
            workload,
            ctx,
            batch,
            d_over_n,
        } => {
            let eff_recipe = recipe.unwrap_or_else(|| {
                if budget_gb.is_some() {
                    "budget".to_owned()
                } else {
                    "m31-maxctx".to_owned()
                }
            });
            return quantize::run_quantize(quantize::QuantizeArgs {
                input,
                imatrix,
                tp,
                recipe: eff_recipe,
                output_dir,
                threads,
                analyze,
                budget_gb,
                workload,
                ctx,
                batch,
                d_over_n,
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
        _ => {}
    }

    let pref = BackendPreference::parse(&cli.backend)?;
    let dev = UmaDevice::init(pref).context("failed to initialize CubeCL UMA device")?;

    match cli.command {
        Commands::Quantize { .. }
        | Commands::RdmaBench { .. }
        | Commands::Eval { .. }
        | Commands::Media { .. }
        | Commands::Ops { .. }
        | Commands::Lora { .. } => {
            unreachable!()
        }
        Commands::Info => {
            let (stack, npu) = resolve_stack_config(&dev, cli.config.as_deref())?;
            cmd_info(&dev, Some(&stack), Some(&npu))
        }
        Commands::Config { json } => {
            let (stack, _) = resolve_stack_config(&dev, cli.config.as_deref())?;
            cmd_config(&stack, json)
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
            dist,
            ssd,
            lora,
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
                dist.to_config()?,
                lora.parse_specs()?,
            )
        }
        Commands::Bench {
            model,
            synthetic,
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
            dist,
            ssd,
            lora,
            npu,
        } => {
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
            cmd_bench(
                dev,
                model,
                synthetic,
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
                            },
                            max_context_len: spec.max_context_len,
                            kv_dtype: spec.kv_dtype,
                            max_batch: spec.max_batch.unwrap_or(stack.engine.default_max_batch),
                            loras: lora_specs.clone(),
                            npu_offload: spec.npu_offload.clone(),
                            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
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
                        },
                        max_context_len: stack.engine.default_context_len,
                        kv_dtype: kv_dt,
                        max_batch: stack.engine.default_max_batch,
                        loras: lora_specs,
                        npu_offload: stack.npu.clone(),
                        reserve_ram_fraction: stack.engine.reserve_ram_fraction,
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
    let mut stack = match config_path {
        Some(path) => StackConfig::load_from_file(path)?,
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

fn cmd_config(stack: &StackConfig, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(stack)?);
        return Ok(());
    }
    println!("dubu stack config (resolved)");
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

fn cmd_info(
    dev: &UmaDevice,
    stack: Option<&StackConfig>,
    npu_override: Option<&NpuCapability>,
) -> Result<()> {
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    let p = &dev.profile;
    let topo = MemoryTopology::detect();
    let ram = topo.total_reported_bytes;
    let budget = UmaMemoryBudget::for_topology(&topo);
    println!("dubu-engine device info");
    println!("  Adapter          : {}", p.name);
    println!("  Fingerprint      : {}", dev.fingerprint);
    println!("  Backend          : {}", p.backend_name);
    println!("  Target family    : {:?}", p.family);
    println!("  Unified memory   : {}", p.unified_memory);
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
            "  NPU              : mode={}, draft_tokens={}, prefill_min_batch={}, max_cache={:.0} MiB",
            cfg.npu.mode.as_str(),
            cfg.npu.draft_tokens,
            cfg.npu.prefill_min_batch,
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
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype,
            max_batch: stack.engine.default_max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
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
            "ssd offload: table {:.2} GiB, dram cache {:.1} MiB, hit {:.1}% (hits={}, misses={}, dedup={}), reads={} ({:.2} MiB), direct_io={}",
            st.ssd_table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            st.dram_cache_bytes as f64 / (1024.0 * 1024.0),
            st.hit_rate() * 100.0,
            st.cache_hits,
            st.cache_misses,
            st.batch_dedup_hits,
            st.ssd_reads,
            st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
            st.direct_io_active,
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
            "npu offload: backend={} mode={} gemm_ops={} prefill_chunks={} ({:.2} ms) draft={}/{} ({:.2} ms) fallbacks={}",
            npu.backend,
            npu.mode.as_str(),
            npu.gemm_ops_offloaded,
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

fn cmd_rdma_bench(iters: usize, dist_cfg: DistConfig) -> Result<()> {
    let comm = dubu_dist::init_comm(&dist_cfg)?
        .context("rdma-bench requires --world-size >= 2 and --dist-mode tp|pp")?;
    let rows = dubu_dist::bench_allreduce(
        &*comm,
        &[3072, 6144, 32768, 262144, 1_572_864, 4_194_304],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "=== AllReduce Benchmark (transport={}, wire={:?}, world={}) ===",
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

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    dev: UmaDevice,
    model: Option<PathBuf>,
    synthetic: bool,
    save_calibration: bool,
    quant_lab: bool,
    profile: bool,
    repack_soa: bool,
    iters: usize,
    stack: &StackConfig,
    npu_probe: &NpuCapability,
    kv_dtype: KvDType,
    batch_decode: usize,
    prompt_len: Option<usize>,
    gen_len: Option<usize>,
    speculative_ngram: bool,
    speculative_mtp: bool,
    speculative_self_draft: bool,
    speculative_k: usize,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
) -> Result<()> {
    cmd_info(&dev, Some(stack), Some(npu_probe))?;
    println!();
    if quant_lab {
        run_quant_lab(&dev, iters)?;
        if !synthetic && model.is_none() {
            return Ok(());
        }
    }
    if synthetic || (model.is_none() && !quant_lab) {
        let (read_gbs, copy_gbs) = run_synthetic_bench(&dev, iters)?;
        if save_calibration {
            let cal = HardwareCalibration {
                schema_version: HardwareCalibration::CURRENT_SCHEMA_VERSION,
                fingerprint: dev.fingerprint.clone(),
                adapter_name: dev.profile.name.clone(),
                measured_stream_read_gbs: read_gbs,
                measured_stream_copy_gbs: copy_gbs,
                dense_gemv_max_batch: Some(dev.profile.dense_gemv_max_batch),
                q4k_ksplit: Some(dev.profile.q4k_ksplit),
                kv_row_pad_bytes: Some(dev.profile.kv_row_pad_bytes),
            };
            let path = cal.save_cached()?;
            println!("Saved hardware calibration to {}", path.display());
        }
    }
    if let Some(model_path) = model {
        println!(
            "\n=== End-to-End GGUF Benchmark ({}) ===",
            model_path.display()
        );
        let is_amd_uma = dev.profile.is_high_throughput_gpu();
        let t_load = Instant::now();
        let engine = Engine::load_dist(
            dev,
            &model_path,
            EngineConfig {
                load_options: LoadOptions {
                    repack_soa,
                    use_cache: true,
                    ssd_offload: stack.ssd.clone(),
                },
                max_context_len: stack.engine.default_context_len,
                kv_dtype,
                max_batch: stack.engine.default_max_batch,
                loras,
                npu_offload: stack.npu.clone(),
                reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            },
            &dist_cfg,
        )?;
        if run_if_worker_rank(&engine, &dist_cfg)? {
            return Ok(());
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "load: {load_ms:.1} ms | GPU resident: {:.2} MiB | host PLE: {:.2} MiB | SSD offload: {:.2} GiB | KV: {:.2} MiB | scratch: {:.2} MiB | UMA: {:.2}/{:.2} GiB | arch: {:?}",
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.host_weights_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.ssd_offload_bytes as f64 / gib,
            engine.budget.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.scratch_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.allocated_bytes() as f64 / gib,
            engine.budget.allocatable_bytes() as f64 / gib,
            engine.model.config.arch
        );

        let vocab = engine.tokenizer.vocab_size().max(1);
        // Warmup shader pipelines & allocator (> dense_gemv_max_batch + speculative/verify kernels).
        let warmup_len = if is_amd_uma { 64 } else { 16 };
        let warmup_gen = if speculative_mtp || speculative_ngram || speculative_self_draft {
            speculative_k.max(2) + 4
        } else {
            2
        };
        let warmup_ids: Vec<u32> = (0..warmup_len)
            .map(|i| ((i * 5 + 3) % vocab) as u32)
            .collect();
        let _ = engine.generate_tokens_isolated(
            &warmup_ids,
            &GenerateParams {
                max_tokens: warmup_gen,
                temperature: 0.0,
                stop_tokens: vec![],
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_draft_k: speculative_k,
                ..GenerateParams::default()
            },
            None,
        )?;

        let custom_case;
        let cases: &[(usize, usize)] = if prompt_len.is_some() || gen_len.is_some() {
            custom_case = [(prompt_len.unwrap_or(512), gen_len.unwrap_or(64))];
            &custom_case
        } else if is_amd_uma {
            &[(64, 32), (128, 64), (512, 64)]
        } else {
            &[(64, 32), (128, 64)]
        };
        for (idx, &(pp, tg)) in cases.iter().enumerate() {
            // Use disjoint prompt sequences so longer runs do not reuse earlier prefix KV blocks.
            let prompt_ids: Vec<u32> = (0..pp)
                .map(|i| ((i * (7 + idx * 4) + idx * 1009 + 1) % vocab) as u32)
                .collect();
            let params = GenerateParams {
                max_tokens: tg,
                temperature: 0.0,
                stop_tokens: vec![],
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_draft_k: speculative_k,
                ..GenerateParams::default()
            };
            let (_out, stats) = engine.generate_tokens_isolated(&prompt_ids, &params, None)?;
            println!(
                "pp{pp}: {:.2} tok/s (TTFT {:.1} ms) | tg{tg}: {:.2} tok/s | eff BW: {:.2} GB/s ({:.1}% peak) | launches: {} | comm: {:.1} ms ({} AR)",
                stats.prefill_tok_s,
                stats.ttft_ms,
                stats.decode_tok_s,
                stats.effective_bandwidth_gbs,
                stats.peak_bandwidth_pct,
                stats.kernel_launches,
                stats.comm_ms,
                stats.allreduce_calls,
            );
            if stats.draft_proposed_tokens > 0 {
                println!(
                    "  speculative: accepted {}/{} draft tokens ({:.1}% accept)",
                    stats.draft_accepted_tokens,
                    stats.draft_proposed_tokens,
                    (stats.draft_accepted_tokens as f64 / stats.draft_proposed_tokens as f64)
                        * 100.0,
                );
            }
        }

        if batch_decode > 1 {
            let b_slots = batch_decode.min(dubu_models::MAX_SPEC_VERIFY_K);
            let b_prompts: Vec<Vec<u32>> = (0..b_slots)
                .map(|slot| {
                    (0..64 + slot * 7)
                        .map(|i| ((i * 11 + slot * 97 + 5) % vocab) as u32)
                        .collect()
                })
                .collect();
            let (_outs, bst) = engine.generate_batch_greedy(&b_prompts, 32)?;
            println!(
                "batch-decode B={}: {} total decode tok | agg_decode: {:.2} tok/s ({:.2} tok/s/slot) | agg_eff BW: {:.2} GB/s | prefill: {:.2} tok/s",
                bst.slots,
                bst.total_decode_tokens,
                bst.aggregate_decode_tok_s,
                bst.per_slot_decode_tok_s,
                bst.effective_bandwidth_gbs,
                bst.prefill_tok_s,
            );
        }

        if profile {
            if engine.model.config.arch == dubu_models::ModelArch::MiniMaxM3 {
                let print_m3_profile = |title: &str, p: dubu_models::MiniMaxM3DecodeProfile| {
                    println!("\n--- {title} ---");
                    let pct = |v: f64| 100.0 * v / p.total_ms.max(1e-6);
                    println!(
                        "  Embed / PP recv  : {:7.2} ms ({:5.1}%)",
                        p.embed_ms,
                        pct(p.embed_ms)
                    );
                    println!(
                        "  Attn norm + QKV  : {:7.2} ms ({:5.1}%)",
                        p.attn_norm_qkv_ms,
                        pct(p.attn_norm_qkv_ms)
                    );
                    println!(
                        "  RoPE + KV_Q4_H   : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_write_ms,
                        pct(p.rope_kv_write_ms)
                    );
                    println!(
                        "  MSA Indexer      : {:7.2} ms ({:5.1}%)",
                        p.indexer_ms,
                        pct(p.indexer_ms)
                    );
                    println!(
                        "  FlashAttention   : {:7.2} ms ({:5.1}%)",
                        p.attn_ms,
                        pct(p.attn_ms)
                    );
                    println!(
                        "  O proj           : {:7.2} ms ({:5.1}%)",
                        p.o_proj_ms,
                        pct(p.o_proj_ms)
                    );
                    println!(
                        "  RDMA AllRed Attn : {:7.2} ms ({:5.1}%)",
                        p.comm_attn_ms,
                        pct(p.comm_attn_ms)
                    );
                    println!(
                        "  FFN norm + FWHT  : {:7.2} ms ({:5.1}%)",
                        p.ffn_norm_ms,
                        pct(p.ffn_norm_ms)
                    );
                    println!(
                        "  Dense / Shared   : {:7.2} ms ({:5.1}%)",
                        p.shared_ffn_ms,
                        pct(p.shared_ffn_ms)
                    );
                    println!(
                        "  MoE router+topK  : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        pct(p.moe_router_ms)
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        pct(p.moe_experts_ms)
                    );
                    println!(
                        "  RDMA AllRed FFN  : {:7.2} ms ({:5.1}%)",
                        p.comm_ffn_ms,
                        pct(p.comm_ffn_ms)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        pct(p.lm_head_ms)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches, {:.2} MiB comm)",
                        p.total_ms,
                        p.kernel_launches,
                        p.comm_bytes as f64 / (1024.0 * 1024.0)
                    );
                };
                if let Some(p) = engine.profile_minimax_m3_decode()? {
                    print_m3_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_minimax_m3_prefill(64)? {
                    print_m3_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_minimax_m3_prefill(512)? {
                    print_m3_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else if engine.model.config.arch == dubu_models::ModelArch::Qwen4 {
                let print_q4_profile = |title: &str, p: dubu_models::Qwen4DecodeProfile| {
                    println!("\n--- {title} ---");
                    println!(
                        "  Embed            : {:7.2} ms ({:5.1}%)",
                        p.embed_ms,
                        100.0 * p.embed_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  PLE              : {:7.2} ms ({:5.1}%)",
                        p.ple_ms,
                        100.0 * p.ple_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  HC mix/inject    : {:7.2} ms ({:5.1}%)",
                        p.hc_ms,
                        100.0 * p.hc_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  DeltaNet         : {:7.2} ms ({:5.1}%)",
                        p.deltanet_ms,
                        100.0 * p.deltanet_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  QSA              : {:7.2} ms ({:5.1}%)",
                        p.qsa_ms,
                        100.0 * p.qsa_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE router       : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        100.0 * p.moe_router_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE shared       : {:7.2} ms ({:5.1}%)",
                        p.moe_shared_ms,
                        100.0 * p.moe_shared_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        100.0 * p.moe_experts_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.kernel_launches
                    );
                };
                if let Some(p) = engine.profile_qwen4_decode()? {
                    print_q4_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_qwen4_prefill(64)? {
                    print_q4_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_qwen4_prefill(512)? {
                    print_q4_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else if engine.model.config.arch == dubu_models::ModelArch::Hy4Flash {
                let print_hy4_profile = |title: &str, p: dubu_models::Hy4FlashDecodeProfile| {
                    println!("\n--- {title} ---");
                    let t = p.total_ms.max(1e-6);
                    println!(
                        "  Engram           : {:7.2} ms ({:5.1}%)",
                        p.engram_ms,
                        100.0 * p.engram_ms / t
                    );
                    println!(
                        "  HC mix/pre/post  : {:7.2} ms ({:5.1}%)",
                        p.hc_ms,
                        100.0 * p.hc_ms / t
                    );
                    println!(
                        "  MLA Q/KV proj    : {:7.2} ms ({:5.1}%)",
                        p.mla_proj_ms,
                        100.0 * p.mla_proj_ms / t
                    );
                    println!(
                        "  RoPE + KV write  : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_ms,
                        100.0 * p.rope_kv_ms / t
                    );
                    println!(
                        "  Indexer (kpool)  : {:7.2} ms ({:5.1}%)",
                        p.indexer_ms,
                        100.0 * p.indexer_ms / t
                    );
                    println!(
                        "  FlashMLA attn    : {:7.2} ms ({:5.1}%)",
                        p.attn_ms,
                        100.0 * p.attn_ms / t
                    );
                    println!(
                        "  MLA O/gate/V_b   : {:7.2} ms ({:5.1}%)",
                        p.attn_out_ms,
                        100.0 * p.attn_out_ms / t
                    );
                    println!(
                        "  MoE router       : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        100.0 * p.moe_router_ms / t
                    );
                    println!(
                        "  MoE latent proj  : {:7.2} ms ({:5.1}%)",
                        p.moe_latent_ms,
                        100.0 * p.moe_latent_ms / t
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        100.0 * p.moe_experts_ms / t
                    );
                    println!(
                        "  MoE shared       : {:7.2} ms ({:5.1}%)",
                        p.moe_shared_ms,
                        100.0 * p.moe_shared_ms / t
                    );
                    println!(
                        "  FFN dense+shared : {:7.2} ms ({:5.1}%)",
                        p.ffn_ms,
                        100.0 * p.ffn_ms / t
                    );
                    println!(
                        "  TP AllReduce     : {:7.2} ms ({:5.1}%)",
                        p.comm_ms,
                        100.0 * p.comm_ms / t
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / t
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.launches
                    );
                };
                if let Some(p) = engine.profile_hy4_flash_decode()? {
                    print_hy4_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_hy4_flash_prefill(64)? {
                    print_hy4_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_hy4_flash_prefill(512)? {
                    print_hy4_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else {
                let print_profile = |title: &str, p: dubu_models::Gemma4DecodeProfile| {
                    println!("\n--- {title} ---");
                    println!(
                        "  Embed + PLE init : {:7.2} ms ({:5.1}%)",
                        p.embed_and_ple_init_ms,
                        100.0 * p.embed_and_ple_init_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Q/K/V proj       : {:7.2} ms ({:5.1}%)",
                        p.qkv_proj_ms,
                        100.0 * p.qkv_proj_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  RoPE + KV write  : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_ms,
                        100.0 * p.rope_kv_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  FlashAttention   : {:7.2} ms ({:5.1}%)",
                        p.flash_attn_ms,
                        100.0 * p.flash_attn_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  O proj + post    : {:7.2} ms ({:5.1}%)",
                        p.o_proj_ms,
                        100.0 * p.o_proj_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  FFN GeGLU + post : {:7.2} ms ({:5.1}%)",
                        p.ffn_ms,
                        100.0 * p.ffn_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  PLE gate + proj  : {:7.2} ms ({:5.1}%)",
                        p.ple_layer_ms,
                        100.0 * p.ple_layer_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.kernel_launches
                    );
                };
                if let Some(p) = engine.profile_decode()? {
                    print_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_prefill(64)? {
                    print_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_prefill(512)? {
                    print_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            }
        }
        if let Some(st) = engine.ssd_offload_stats() {
            println!(
                "ssd offload: table {:.2} GiB | dram cache {:.1} MiB | hit {:.1}% (hits={}, misses={}, dedup={}) | reads={} ({:.2} MiB) | direct_io={}",
                st.ssd_table_bytes as f64 / gib,
                st.dram_cache_bytes as f64 / (1024.0 * 1024.0),
                st.hit_rate() * 100.0,
                st.cache_hits,
                st.cache_misses,
                st.batch_dedup_hits,
                st.ssd_reads,
                st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
                st.direct_io_active,
            );
        }
        let kv_st = engine.kv_offload_stats();
        if kv_st.ssd_spills > 0 || kv_st.ssd_restores > 0 {
            println!(
                "kv spill: evictions={} | spills={} ({:.2} MiB) | restores={} ({:.2} MiB, batches={}, inflight_hits={}) | direct_io={}",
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
        let _ = engine.shutdown_workers();
    }
    Ok(())
}

fn run_synthetic_bench(dev: &UmaDevice, iters: usize) -> Result<(f64, f64)> {
    println!("=== UMA Roofline Microbenchmarks (iters={iters}) ===");
    let peak_bw = dev.profile.estimated_bandwidth_gbs;

    // 0. STREAM DRAM Bandwidth Ceiling (128 MiB buffer > all LLC/MALL caches)
    let (stream_read_gbs, stream_copy_gbs) = {
        let stream_bytes = 128usize * 1024 * 1024;
        let stream_len = stream_bytes / 4;
        let g_src = dev.empty_f32(stream_len);
        let g_dst = dev.empty_f32(stream_len);
        let g_red = dev.empty_f32(262_144);

        dubu_kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        dev.sync()?;
        let t_r = Instant::now();
        for _ in 0..iters {
            dubu_kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        }
        dev.sync()?;
        let read_ms = t_r.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let read_gbs = (stream_bytes as f64 / (read_ms / 1000.0)) / 1e9;

        dubu_kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        dev.sync()?;
        let t_c = Instant::now();
        for _ in 0..iters {
            dubu_kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        }
        dev.sync()?;
        let copy_ms = t_c.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let copy_gbs = ((stream_bytes * 2) as f64 / (copy_ms / 1000.0)) / 1e9;

        println!(
            "STREAM 128MiB (>LLC)         | Read: {read_ms:6.3} ms ({read_gbs:6.1} GB/s, {:.1}% peak) | Copy: {copy_ms:6.3} ms ({copy_gbs:6.1} GB/s, {:.1}% peak)",
            (read_gbs / peak_bw) * 100.0,
            (copy_gbs / peak_bw) * 100.0,
        );
        (read_gbs, copy_gbs)
    };

    // 1. Q4_K Direct vs Q4_K SoA GEMV across real LLM layer shapes
    // Including 14336x6144 (Qwen/Llama-27B MLP down/gate = 47.25 MiB > Strix Halo 32 MiB MALL!)
    for (rows, cols, label) in [
        (4096usize, 4096usize, "Attn Q/O [4096x4096]"),
        (14336usize, 4096usize, "MLP Gate/Up [14336x4096]"),
        (14336usize, 6144usize, "27B MLP >MALL [14336x6144]"),
    ] {
        let mut raw_q4k = Vec::with_capacity(rows * DType::Q4_K.row_bytes(cols)?);
        let row_pattern: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.017).sin() * 0.5)
            .collect();
        let q_row = quantize_q4_k_row(&row_pattern)?;
        for _ in 0..rows {
            raw_q4k.extend_from_slice(&q_row);
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.023).cos()).collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        let g_direct = dev.create_u32_from_bytes(&raw_q4k);

        // Warmup + Direct Q4_K
        gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        }
        dev.sync()?;
        let direct_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let direct_bytes = (raw_q4k.len() + cols * 4 + rows * 4) as f64;
        let direct_gbs = (direct_bytes / (direct_ms / 1000.0)) / 1e9;

        // Repack SoA
        let rep = repack_q4_k(&raw_q4k, rows, cols)?;
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let soa_bytes = ((rep.qs.len() + rep.scales_mins.len()) * 4 + cols * 4 + rows * 4) as f64;

        gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        }
        dev.sync()?;
        let soa1_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa1_gbs = (soa_bytes / (soa1_ms / 1000.0)) / 1e9;

        let partial = dev.empty_f32(rows * 2);
        gemv::gemv_q4k_soa(
            dev,
            &g_qs,
            &g_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            1,
            2,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(
                dev,
                &g_qs,
                &g_sm,
                &gx,
                &gout,
                Some(&partial),
                rows,
                cols,
                1,
                2,
            );
        }
        dev.sync()?;
        let soa2_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa2_gbs = (soa_bytes / (soa2_ms / 1000.0)) / 1e9;

        println!(
            "{label:<28} | Direct Q4_K: {direct_ms:6.3} ms ({direct_gbs:6.1} GB/s) | SoA k=1: {soa1_ms:6.3} ms ({soa1_gbs:6.1} GB/s, {:.1}% peak, {:.2}x) | SoA k=2: {soa2_ms:6.3} ms ({soa2_gbs:6.1} GB/s)",
            (soa1_gbs / peak_bw) * 100.0,
            direct_ms / soa1_ms
        );

        if rows == 4096 && cols == 4096 {
            gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            dev.sync()?;
            let t_rp = Instant::now();
            for _ in 0..iters {
                gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            }
            dev.sync()?;
            let rp_ms = t_rp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let rp_gbs = (soa_bytes / (rp_ms / 1000.0)) / 1e9;
            println!(
                "GEMV Q4_K Row-Pair [4096x4096]| {rp_ms:6.3} ms ({rp_gbs:6.1} GB/s, {:.1}% peak, {:.2}x vs Direct)",
                (rp_gbs / peak_bw) * 100.0,
                direct_ms / rp_ms
            );
        }

        // Prefill Q4_K SoA GEMM (B=64) on [4096x4096]
        if rows == 4096 && cols == 4096 {
            let batch = 64usize;
            let gx_b = dev.empty_f32(batch * cols);
            let gout_b = dev.empty_f32(batch * rows);
            gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
            dev.sync()?;
            let tg = Instant::now();
            for _ in 0..iters {
                gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
            }
            dev.sync()?;
            let gemm_ms = tg.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let tflops =
                (2.0 * (batch as f64) * (rows as f64) * (cols as f64) / (gemm_ms / 1000.0)) / 1e12;
            println!("Prefill GEMM Q4_K SoA B=64   | {gemm_ms:6.3} ms ({tflops:.2} eff TFLOPS)");
        }
    }

    // 2. Q8_0 SoA GEMV [4096x4096]
    {
        let rows = 4096usize;
        let cols = 4096usize;
        let row_pattern: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.013).sin()).collect();
        let q_row = quantize_q8_0_row(&row_pattern)?;
        let mut raw_q8 = Vec::with_capacity(rows * q_row.len());
        for _ in 0..rows {
            raw_q8.extend_from_slice(&q_row);
        }
        let rep8 = repack_q8_0(&raw_q8, rows, cols)?;
        let g_q = dev.create_u32(&rep8.qs);
        let g_s = dev.create_u32(&rep8.scales);
        let gx = dev.empty_f32(cols);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q8_0_soa(
            dev,
            &g_q,
            &g_s,
            &gx,
            &gout,
            rows,
            cols,
            rep8.scales_per_row_u32,
            1,
        );
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q8_0_soa(
                dev,
                &g_q,
                &g_s,
                &gx,
                &gout,
                rows,
                cols,
                rep8.scales_per_row_u32,
                1,
            );
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bytes = ((rep8.qs.len() + rep8.scales.len()) * 4 + cols * 4 + rows * 4) as f64;
        let gbs = (bytes / (ms / 1000.0)) / 1e9;
        println!(
            "GEMV Q8_0 SoA [4096x4096]    | {ms:6.3} ms ({gbs:6.1} GB/s, {:.1}% peak)",
            (gbs / peak_bw) * 100.0
        );
    }

    // 3. Fused Add + RMSNorm & SwiGLU
    {
        let res = dev.empty_f32(4096);
        let delta = dev.empty_f32(4096);
        let w = dev.empty_f32(4096);
        let normed = dev.empty_f32(4096);
        norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("Fused Add+RMSNorm [1x4096]   | {ms:6.3} ms");

        let g = dev.empty_f32(14336);
        let u = dev.empty_f32(14336);
        let o = dev.empty_f32(14336);
        activation::fused_swiglu(dev, &g, &u, &o, 14336);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu(dev, &g, &u, &o, 14336);
        }
        dev.sync()?;
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("Fused SwiGLU [1x14336]       | {ms2:6.3} ms");
    }

    // 4. FlashAttention Decode ctx=2048 (F16 vs Q8_0 KV)
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.empty_f32(n_heads * head_dim);
        let g_out = dev.empty_f32(n_heads * head_dim);
        let g_split = dev.empty_f32(n_heads * 16 * (head_dim + 2));

        for kv_q8 in [false, true] {
            let stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let words = n_blocks * block_size * n_kv_heads * stride_u32;
            let k_c = dev.empty_u32(words);
            let v_c = dev.empty_u32(words);
            attention::flash_attention_with_split(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out,
                Some(&g_split),
                ctx_len - 1,
                1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                kv_q8,
            );
            dev.sync()?;
            let t = Instant::now();
            for _ in 0..iters {
                attention::flash_attention_with_split(
                    dev,
                    &g_q,
                    &g_table,
                    &k_c,
                    &v_c,
                    &g_out,
                    Some(&g_split),
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    stride_u32,
                    kv_q8,
                );
            }
            dev.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
            let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
            println!(
                "FlashAttn Decode ctx={ctx_len} {} | {ms:6.3} ms ({gbs:6.1} GB/s)",
                if kv_q8 { "Q8_0" } else { "F16 " }
            );
        }
    }

    // 5. Frontier Activations (GeGLU, SwiGLU-OAI, SiTU)
    {
        let n = 14336usize;
        let g = dev.zeros_f32(n);
        let u = dev.zeros_f32(n);
        let o = dev.zeros_f32(n);

        activation::fused_geglu(dev, &g, &u, &o, n);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            activation::fused_geglu(dev, &g, &u, &o, n);
        }
        dev.sync()?;
        let geglu_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        }
        dev.sync()?;
        let oai_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        }
        dev.sync()?;
        let situ_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "Frontier Acts [1x14336]      | GeGLU: {geglu_ms:6.3} ms | SwiGLU-OAI: {oai_ms:6.3} ms | SiTU: {situ_ms:6.3} ms"
        );
    }

    // 6. Frontier Recurrent & Hyper-Connection Ops
    {
        let nkh = 16usize;
        let nvh = 32usize;
        let dk = 128usize;
        let dv = 128usize;
        let q = dev.zeros_f32(nkh * dk);
        let k = dev.zeros_f32(nkh * dk);
        let v = dev.zeros_f32(nvh * dv);
        let beta = dev.create_f32(&vec![0.1; nvh]);
        let g = dev.create_f32(&vec![-0.1; nvh]);
        let state = dev.zeros_f32(nvh * dk * dv);
        let out = dev.zeros_f32(nvh * dv);
        deltanet::gated_delta_rule_step(
            dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            deltanet::gated_delta_rule_step(
                dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
            );
        }
        dev.sync()?;
        let dn_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let sc_x = dev.zeros_f32(8 * 128);
        let sc_state = dev.zeros_f32(3 * 8 * 128);
        let sc_w = dev.zeros_f32(4 * 8 * 128);
        let sc_out = dev.zeros_f32(8 * 128);
        shortconv::causal_shortconv(
            dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            shortconv::causal_shortconv(
                dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
            );
        }
        dev.sync()?;
        let sc_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let hc = 4usize;
        let raw = dev.zeros_f32((2 + hc) * hc);
        let sc = dev.create_f32(&[0.2, 0.2, 0.2]);
        let base = dev.zeros_f32((2 + hc) * hc);
        let pre = dev.zeros_f32(hc);
        let post = dev.zeros_f32(hc);
        let comb = dev.zeros_f32(hc * hc);
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
            );
        }
        dev.sync()?;
        let mhc_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "Frontier Recurrent & mHC     | DeltaNet: {dn_ms:6.3} ms | ShortConv: {sc_ms:6.3} ms | Sinkhorn mHC: {mhc_ms:6.3} ms"
        );
    }

    // 7. Plane-Reduced QSA/MSA Sparse Attention & Block Indexer
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let top_k = 256usize;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.zeros_f32(n_heads * head_dim);
        let g_out = dev.zeros_f32(n_heads * head_dim);
        let stride_u32 = head_dim / 2;
        let words = n_blocks * block_size * n_kv_heads * stride_u32;
        let k_c = dev.zeros_u32(words);
        let v_c = dev.zeros_u32(words);
        let sel_pos: Vec<u32> = (0..top_k as u32).map(|i| i * 8).collect();
        let g_sel = dev.create_u32(&sel_pos);
        let g_cnt = dev.create_u32(&[top_k as u32]);
        let attn_cfg = attention::AttnConfig {
            scale: 1.0 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        };
        attention::sparse_flash_attention(
            dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
            head_dim, block_size, stride_u32, top_k, false, attn_cfg,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            attention::sparse_flash_attention(
                dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
                head_dim, block_size, stride_u32, top_k, false, attn_cfg,
            );
        }
        dev.sync()?;
        let sparse_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let n_ih = 4usize;
        let idim = 64usize;
        let n_pools = 128usize;
        let iq = dev.zeros_f32(n_ih * idim);
        let ik_pool = dev.zeros_f32(n_pools * idim);
        let s_out = dev.zeros_f32(n_pools);
        indexer::qsa_score_blocks(
            dev,
            &iq,
            &ik_pool,
            &s_out,
            1,
            ctx_len - 1,
            n_ih,
            idim,
            n_pools,
            16,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            indexer::qsa_score_blocks(
                dev,
                &iq,
                &ik_pool,
                &s_out,
                1,
                ctx_len - 1,
                n_ih,
                idim,
                n_pools,
                16,
            );
        }
        dev.sync()?;
        let idx_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "SparseAttn & Indexer         | SparseAttn k={top_k}: {sparse_ms:6.3} ms | QSA Indexer ({n_pools} pools): {idx_ms:6.3} ms"
        );
        // Also measure U_PROG24_full [12288x6144] B=128 (shared/dense/attn prefill proxy)
        let pr = 12288usize;
        let pc = 6144usize;
        let p_u32 = (pr.div_ceil(2) * 2) * (pc / 32) * 2;
        let p_sc_u32 = pr.div_ceil(2) * (pc / 32);
        let p_hi = dev.empty_u32(p_u32);
        let p_lo = dev.empty_u32(p_u32);
        let p_sc = dev.empty_u32(p_sc_u32);
        let p_gx = dev.empty_f32(128 * pc);
        let p_go = dev.empty_f32(128 * pr);
        let use_dp4a_gemm = dev.supports_native_dp4a && !dev.supports_cmma_f16_f32;
        let p_xq8_qs = dev.empty_u32((128 * pc / 4).max(4));
        let p_xq8_sc = dev.empty_f32((128 * pc / 32).max(1));
        if use_dp4a_gemm {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, &p_gx, &p_xq8_qs, &p_xq8_sc, 128 * pc);
            uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
            );
        } else {
            uma_quant_kernels::gemm_uprog24_full(
                dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
            );
        }
        dev.sync()?;
        let tp = Instant::now();
        for _ in 0..iters {
            if use_dp4a_gemm {
                uma_quant_kernels::fwht_rows_block32_q8_1(
                    dev,
                    &p_gx,
                    &p_xq8_qs,
                    &p_xq8_sc,
                    128 * pc,
                );
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                    dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
                );
            } else {
                uma_quant_kernels::gemm_uprog24_full(
                    dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
                );
            }
        }
        dev.sync()?;
        let tp_ms = tp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tp_bytes = ((p_u32 * 2 + p_sc_u32) * 4) as f64;
        println!(
            "  uprog24_full [12288x6144] B=128 | {tp_ms:6.3} ms | eff_bw={:6.1} GB/s ({:5.1} tok/s eq)",
            (tp_bytes / (tp_ms / 1000.0)) / 1e9,
            128.0 / (tp_ms / 1000.0)
        );
    }

    Ok((stream_read_gbs, stream_copy_gbs))
}

fn gen_normal_vec(len: usize, seed: u64, std_dev: f32) -> Vec<f32> {
    let mut state = seed;
    let mut next_u01 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) + 0.5) / 16_777_216.0f32
    };
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1 = next_u01().clamp(1e-6, 1.0 - 1e-6);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt() * std_dev;
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if i + 1 < len {
            out.push(r * theta.sin());
        }
        i += 2;
    }
    out
}

fn run_quant_lab(dev: &UmaDevice, iters: usize) -> Result<()> {
    let peak_bw = dev.profile.estimated_bandwidth_gbs;
    println!("=== UMA Quantization Research Lab (iters={iters}) ===");

    // Explicit GPU clock warmup (14336x4096)
    {
        let rows = 14336usize;
        let cols = 4096usize;
        let w = vec![0.01f32; rows * cols];
        let uq = dubu_core::quantize_uq4_bf(&w, rows, cols)?;
        let g_qs = dev.create_u32(&uq.qs);
        let g_sm = dev.create_u32(&uq.scales_mins);
        let g_x = dev.empty_f32(cols);
        let g_o = dev.empty_f32(rows);
        for _ in 0..20 {
            uma_quant_kernels::gemv_uq4_bf_rowquad(dev, &g_qs, &g_sm, &g_x, &g_o, rows, cols);
        }
        dev.sync()?;
    }

    // ------------------------------------------------------------------------
    // Part A: Quality Evaluation on [1024 x 4096] across 3 LLM distributions
    // ------------------------------------------------------------------------
    println!("\n--- Part A: Reconstruction & MatVec Quality ([1024 x 4096]) ---");
    {
        let rows = 1024usize;
        let cols = 4096usize;

        // (A) Gaussian
        let w_gauss = gen_normal_vec(rows * cols, 0xA11CE, 0.02);
        let x_gauss = gen_normal_vec(cols, 0xB0B, 1.0);

        // (B) Heavy-tailed LLM (1.5% weight outliers 12x + 2% activation outlier channels 15x)
        let mut w_llm = w_gauss.clone();
        for (idx, v) in w_llm.iter_mut().enumerate() {
            if idx % 67 == 13 {
                *v *= 12.0;
            }
        }
        let mut x_llm = x_gauss.clone();
        for (c, v) in x_llm.iter_mut().enumerate() {
            if c % 50 == 7 {
                *v *= 15.0;
            }
        }

        // (C) Sparse-Gate FFN Down (35% near-zero activations + heavy-tailed channel norms)
        let mut w_ffn = w_gauss.clone();
        for r in 0..rows {
            for c in 0..cols {
                let ch_scale = 0.4 + 2.5 * ((c % 17 == 0) as u32 as f32);
                w_ffn[r * cols + c] *= ch_scale;
            }
        }
        let mut x_ffn = x_gauss.clone();
        for (c, v) in x_ffn.iter_mut().enumerate() {
            if c % 20 < 7 {
                *v *= 0.02;
            } else if c % 31 == 3 {
                *v *= 6.0;
            }
        }

        let eval_suite = |name: &str,
                          bpw: f64,
                          quant_dequant: &dyn Fn(&[f32]) -> Result<Vec<f32>>|
         -> Result<()> {
            let rec_g = quant_dequant(&w_gauss)?;
            let mg = dubu_core::evaluate_quant_quality(&w_gauss, &rec_g, &x_gauss, rows, cols);
            let rec_l = quant_dequant(&w_llm)?;
            let ml = dubu_core::evaluate_quant_quality(&w_llm, &rec_l, &x_llm, rows, cols);
            let rec_f = quant_dequant(&w_ffn)?;
            let mf = dubu_core::evaluate_quant_quality(&w_ffn, &rec_f, &x_ffn, rows, cols);
            println!(
                "{name:<14} | {bpw:4.2} bpw | SQNR {sqnr:5.2} dB | Gauss Cos {cos:7.5} RelL2 {gl2:6.4} | LLM-Out RelL2 {ll2:6.4} | Sparse-FFN RelL2 {fl2:6.4}",
                sqnr = mg.weight_sqnr_db,
                cos = mg.output_cosine_sim,
                gl2 = mg.output_rel_l2,
                ll2 = ml.output_rel_l2,
                fl2 = mf.output_rel_l2,
            );
            Ok(())
        };

        eval_suite("Q4_K (GGML)", 4.50, &|w| {
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let q = quantize_q4_k_row(&w[r * cols..(r + 1) * cols])?;
                dequantize_q4_k_row(&q, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("Q8_0 (GGML)", 8.50, &|w| {
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let q = quantize_q8_0_row(&w[r * cols..(r + 1) * cols])?;
                dequantize_q8_0_row(&q, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("UQ4_BF", 4.50, &|w| {
            let q = dubu_core::quantize_uq4_bf(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uq4_bf_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("UMX4_H (4/6)", 4.25, &|w| {
            let q = dubu_core::quantize_umx4_h(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_umx4_h_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U3_BP (Lloyd)", 3.25, &|w| {
            let q = dubu_core::quantize_u3_bp(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u3_bp_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U3_TMAC", 3.25, &|w| {
            let q = dubu_core::quantize_u3_tmac(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u3_tmac_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U4D_LAT (VQ)", 2.25, &|w| {
            let q = dubu_core::quantize_u4d_lat(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u4d_lat_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U_PROG24_D", 2.25, &|w| {
            let q = dubu_core::quantize_uprog24(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(&q, r, &mut rec[r * cols..(r + 1) * cols], true)?;
            }
            Ok(rec)
        })?;
        eval_suite("U_PROG24_F", 4.25, &|w| {
            let q = dubu_core::quantize_uprog24(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(
                    &q,
                    r,
                    &mut rec[r * cols..(r + 1) * cols],
                    false,
                )?;
            }
            Ok(rec)
        })?;
        eval_suite("U_TQ16 (Tern)", 1.80, &|w| {
            let q = dubu_core::quantize_utq16(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_utq16_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U_DTQ34 (9lvl)", 3.60, &|w| {
            let q = dubu_core::quantize_udtq34(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_udtq34_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
        eval_suite("U_SPQ3 (Outl)", 3.75, &|w| {
            let q = dubu_core::quantize_uspq3(w, rows, cols)?;
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uspq3_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
            Ok(rec)
        })?;
    }

    // ------------------------------------------------------------------------
    // Part B: GPU Kernel Speed, Bandwidth & GWeights/s Roofline
    // ------------------------------------------------------------------------
    println!("\n--- Part B: GPU Roofline Across Real LLM Matrix Shapes ---");
    let cb_buf = dev.create_f32(&dubu_core::codebook_4d_flat());
    let lut_buf = dev.create_u32(&dubu_core::ternary_lut_256());

    let mut prog_draft_ms_27b = 0.0f64;
    let mut prog_verify_b4_ms_27b = 0.0f64;
    let mut q4k_soa_ms_27b = 0.0f64;
    let mut uq4_vec4_ms_27b = 0.0f64;

    for (rows, cols, label) in [
        (4096usize, 4096usize, "Attn Q/O [4096x4096]"),
        (14336usize, 4096usize, "MLP Gate/Up [14336x4096]"),
        (14336usize, 6144usize, "27B MLP >LLC [14336x6144]"),
    ] {
        println!("\n[{label}] ({:.2} M weights)", (rows * cols) as f64 / 1e6);
        let w = gen_normal_vec(rows * cols, 0xCAFE_0001 + rows as u64, 0.02);
        let x = gen_normal_vec(cols, 0xBEEF, 1.0);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        let gout_rot = dev.empty_f32(cols);

        // Online FWHT overhead
        uma_quant_kernels::fwht_block32_shuffle(dev, &gx, &gout_rot, cols);
        dev.sync()?;
        let tfw = Instant::now();
        for _ in 0..iters {
            uma_quant_kernels::fwht_block32_shuffle(dev, &gx, &gout_rot, cols);
        }
        dev.sync()?;
        let fwht_shuf_ms = tfw.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        // Q4_K Direct + SoA baseline
        let row_q4k = quantize_q4_k_row(&w[..cols])?;
        let mut raw_q4k = Vec::with_capacity(rows * row_q4k.len());
        for _ in 0..rows {
            raw_q4k.extend_from_slice(&row_q4k);
        }
        let rep_q4k = repack_q4_k(&raw_q4k, rows, cols)?;
        let g_q4k_qs = dev.create_u32(&rep_q4k.qs);
        let g_q4k_sm = dev.create_u32(&rep_q4k.scales_mins);
        let partial = dev.empty_f32(rows * 2);
        let soa_bytes =
            ((rep_q4k.qs.len() + rep_q4k.scales_mins.len()) * 4 + cols * 4 + rows * 4) as f64;

        gemv::gemv_q4k_soa(
            dev, &g_q4k_qs, &g_q4k_sm, &gx, &gout, None, rows, cols, 1, 1,
        );
        dev.sync()?;
        let t_k1 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(
                dev, &g_q4k_qs, &g_q4k_sm, &gx, &gout, None, rows, cols, 1, 1,
            );
        }
        dev.sync()?;
        let q4k_k1_ms = t_k1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        gemv::gemv_q4k_soa(
            dev,
            &g_q4k_qs,
            &g_q4k_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            1,
            2,
        );
        dev.sync()?;
        let t_k2 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(
                dev,
                &g_q4k_qs,
                &g_q4k_sm,
                &gx,
                &gout,
                Some(&partial),
                rows,
                cols,
                1,
                2,
            );
        }
        dev.sync()?;
        let q4k_k2_ms = t_k2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let base_ms = q4k_k1_ms.min(q4k_k2_ms);

        let report_row = |name: &str, ms: f64, bytes: usize, bpw: f64| {
            let tot_bytes = (bytes + cols * 4 + rows * 4) as f64;
            let gbs = (tot_bytes / (ms / 1000.0)) / 1e9;
            let gw_s = ((rows * cols) as f64 / (ms / 1000.0)) / 1e9;
            println!(
                "  {name:<20} | {bpw:4.2} bpw | {ms:6.3} ms | {gbs:6.1} GB/s ({:5.1}%) | {gw_s:6.2} GW/s | {:5.2}x vs Q4_K SoA",
                (gbs / peak_bw) * 100.0,
                base_ms / ms
            );
        };

        report_row(
            "Q4_K SoA (k=1)",
            q4k_k1_ms,
            (rep_q4k.qs.len() + rep_q4k.scales_mins.len()) * 4,
            5.00,
        );
        report_row(
            "Q4_K SoA (k=2)",
            q4k_k2_ms,
            (rep_q4k.qs.len() + rep_q4k.scales_mins.len()) * 4,
            5.00,
        );
        let _ = soa_bytes;

        let time_kernel =
            |name: &str, bytes: usize, bpw: f64, f: &mut dyn FnMut()| -> Result<f64> {
                f();
                dev.sync()?;
                let t = Instant::now();
                for _ in 0..iters {
                    f();
                }
                dev.sync()?;
                let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                report_row(name, ms, bytes, bpw);
                Ok(ms)
            };

        // Hack 1: UQ4_BF scalar & vec4
        {
            let q = dubu_core::quantize_uq4_bf(&w, rows, cols)?;
            let g_qs = dev.create_u32(&q.qs);
            let g_sm = dev.create_u32(&q.scales_mins);
            time_kernel(
                "UQ4_BF (scalar)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uq4_bf_rowquad(
                        dev, &g_qs, &g_sm, &gx, &gout, rows, cols,
                    );
                },
            )?;
            let v4_ms = time_kernel(
                "UQ4_BF (vec4-128b)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uq4_bf_vec4(dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
                },
            )?;
            if rows == 14336 && cols == 6144 {
                uq4_vec4_ms_27b = v4_ms;
            }
        }

        // Hack 2: UMX4_H SMEM vs Arith
        {
            let q = dubu_core::quantize_umx4_h(&w, rows, cols)?;
            let g_qs = dev.create_u32(&q.qs);
            let g_sc = dev.create_u32(&q.scales);
            time_kernel(
                "UMX4_H (SMEM-LUT)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_umx4_h_rowquad(
                        dev, &g_qs, &g_sc, &gout_rot, &gout, rows, cols, false,
                    );
                },
            )?;
            time_kernel(
                "UMX4_H (Arith)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_umx4_h_rowquad(
                        dev, &g_qs, &g_sc, &gout_rot, &gout, rows, cols, true,
                    );
                },
            )?;
        }

        // Hack 3A & 3B: U3_BP & U3_TMAC
        {
            let q = dubu_core::quantize_u3_bp(&w, rows, cols)?;
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            time_kernel(
                "U3_BP (Lloyd-Max)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u3_bp_rowquad(
                        dev, &g_bp, &g_sc, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;

            let qt = dubu_core::quantize_u3_tmac(&w, rows, cols)?;
            let g_bpt = dev.create_u32(&qt.bitplanes);
            let g_sct = dev.create_u32(&qt.scales);
            time_kernel(
                "U3_TMAC (Reg-LUT)",
                qt.byte_len(),
                qt.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u3_tmac_rowquad(
                        dev, &g_bpt, &g_sct, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
        }

        // Hack 4: U4D_LAT
        {
            let q = dubu_core::quantize_u4d_lat(&w, rows, cols)?;
            let g_c = dev.create_u32(&q.codes);
            let g_s = dev.create_u32(&q.scales);
            time_kernel(
                "U4D_LAT (4D-VQ)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u4d_lat_rowquad(
                        dev, &g_c, &g_s, &cb_buf, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
        }

        // Hack 5: U_PROG24 Draft (B=1) & Verify (B=4)
        {
            let q = dubu_core::quantize_uprog24(&w, rows, cols)?;
            let g_hi = dev.create_u32(&q.plane_hi);
            let g_lo = dev.create_u32(&q.plane_lo);
            let g_sc = dev.create_u32(&q.scales);
            let g_xb = dev.empty_f32(4 * cols);
            let g_ob = dev.empty_f32(4 * rows);
            let d_ms = time_kernel(
                "U_PROG24 Draft B=1",
                q.draft_byte_len(),
                q.draft_bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uprog24_draft(
                        dev, &g_hi, &g_sc, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
            time_kernel(
                "U_PROG24 Full B=1",
                q.full_byte_len(),
                q.full_bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uprog24_verify(
                        dev, &g_hi, &g_lo, &g_sc, &gout_rot, &gout, rows, cols, 1,
                    );
                },
            )?;
            if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
                let g_xq8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
                let g_xq8_sc = dev.empty_f32(cols / 32);
                gemv::quantize_f32_to_q8_1(dev, &gout_rot, &g_xq8_qs, &g_xq8_sc, 1, cols);
                time_kernel(
                    "U_PROG24 Full DP4A B=1",
                    q.full_byte_len(),
                    q.full_bits_per_weight(),
                    &mut || {
                        uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                            dev, &g_hi, &g_lo, &g_sc, &g_xq8_qs, &g_xq8_sc, &gout, rows, cols,
                        );
                    },
                )?;
            }

            // Verify B=4
            uma_quant_kernels::gemv_uprog24_verify(
                dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_ob, rows, cols, 4,
            );
            dev.sync()?;
            let tv = Instant::now();
            for _ in 0..iters {
                uma_quant_kernels::gemv_uprog24_verify(
                    dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_ob, rows, cols, 4,
                );
            }
            dev.sync()?;
            let v_ms = tv.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let v_gbs =
                ((q.full_byte_len() + 4 * cols * 4 + 4 * rows * 4) as f64 / (v_ms / 1000.0)) / 1e9;
            let v_gws = ((4 * rows * cols) as f64 / (v_ms / 1000.0)) / 1e9;
            println!(
                "  {:<20} | {:4.2} bpw | {:6.3} ms | {:6.1} GB/s ({:5.1}%) | {:6.2} GW/s | {:5.2}x eff/tok",
                "U_PROG24 Verify B=4",
                q.full_bits_per_weight(),
                v_ms,
                v_gbs,
                (v_gbs / peak_bw) * 100.0,
                v_gws,
                (base_ms * 4.0) / v_ms
            );
            if rows == 14336 && cols == 6144 {
                q4k_soa_ms_27b = base_ms;
                prog_draft_ms_27b = d_ms;
                prog_verify_b4_ms_27b = v_ms;
            }
        }

        // Hack 6: U_TQ16 (SMEM LUT vs MulShift) & U_DTQ34
        {
            let q = dubu_core::quantize_utq16(&w, rows, cols)?;
            let g_t = dev.create_u32(&q.trits);
            let g_s = dev.create_u32(&q.scales);
            time_kernel(
                "U_TQ16 (SMEM-LUT)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_utq16_rowquad(
                        dev,
                        &g_t,
                        &g_s,
                        &lut_buf,
                        &gx,
                        &gout,
                        rows,
                        cols,
                        q.blocks_per_row,
                        false,
                    );
                },
            )?;
            time_kernel(
                "U_TQ16 (MulShift)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_utq16_rowquad(
                        dev,
                        &g_t,
                        &g_s,
                        &lut_buf,
                        &gx,
                        &gout,
                        rows,
                        cols,
                        q.blocks_per_row,
                        true,
                    );
                },
            )?;

            let q2 = dubu_core::quantize_udtq34(&w, rows, cols)?;
            let g_t1 = dev.create_u32(&q2.trits1);
            let g_t2 = dev.create_u32(&q2.trits2);
            let g_s1 = dev.create_u32(&q2.scales1);
            let g_s2 = dev.create_u32(&q2.scales2);
            time_kernel(
                "U_DTQ34 (9-lvl)",
                q2.byte_len(),
                q2.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_udtq34_rowquad(
                        dev,
                        &g_t1,
                        &g_t2,
                        &g_s1,
                        &g_s2,
                        &lut_buf,
                        &gx,
                        &gout,
                        rows,
                        cols,
                        q2.blocks_per_row,
                    );
                },
            )?;
        }

        // Hack 7: U_SPQ3
        {
            let q = dubu_core::quantize_uspq3(&w, rows, cols)?;
            let g_bp = dev.create_u32(&q.dense.bitplanes);
            let g_sc = dev.create_u32(&q.dense.scales);
            let g_ol = dev.create_u32(&q.outliers);
            time_kernel(
                "U_SPQ3 (Outlier)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uspq3_rowquad(
                        dev, &g_bp, &g_sc, &g_ol, &gx, &gout, rows, cols,
                    );
                },
            )?;
        }

        println!("  [Note] Online FWHT_32(x) overhead: {fwht_shuf_ms:.4} ms");
    }

    // ------------------------------------------------------------------------
    // Part C: Self-Speculative U_PROG24 Speedup Simulation on 27B Shape
    // ------------------------------------------------------------------------
    println!("\n--- Part C: Self-Speculative U_PROG24 (K=3 drafts) on [14336x6144] ---");
    let cycle_ms = 3.0 * prog_draft_ms_27b + prog_verify_b4_ms_27b;
    println!(
        "  Measured primitives: Q4_K SoA = {q4k_soa_ms_27b:.3} ms | UQ4_BF vec4 = {uq4_vec4_ms_27b:.3} ms | Draft(2.25b) = {prog_draft_ms_27b:.3} ms | Verify_B4(4.25b) = {prog_verify_b4_ms_27b:.3} ms"
    );
    for alpha in [0.65f64, 0.75, 0.85] {
        let e_tok = 1.0 + alpha + alpha * alpha + alpha * alpha * alpha;
        let ms_per_tok = cycle_ms / e_tok;
        println!(
            "  alpha={alpha:.2} -> E[tok]={e_tok:.2} in {cycle_ms:.3} ms ({ms_per_tok:.3} ms/tok) => {:.2}x vs Q4_K SoA, {:.2}x vs UQ4_BF",
            q4k_soa_ms_27b / ms_per_tok,
            uq4_vec4_ms_27b / ms_per_tok
        );
    }

    // ------------------------------------------------------------------------
    // Part D: Barrier-Free KV_Q4_H FlashAttention vs F16 & Q8_0 (ctx = 2048, 8192)
    // ------------------------------------------------------------------------
    println!(
        "\n--- Part D: KV Cache FlashAttention Decode (n_heads=32, n_kv_heads=8, head_dim=128) ---"
    );
    for ctx_len in [2048usize, 8192usize] {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.empty_f32(n_heads * head_dim);
        let g_out = dev.empty_f32(n_heads * head_dim);

        let mut f16_ms = 0.0f64;
        for kv_q8 in [false, true] {
            let stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let words = n_blocks * block_size * n_kv_heads * stride_u32;
            let k_c = dev.empty_u32(words);
            let v_c = dev.empty_u32(words);
            attention::flash_attention(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out,
                ctx_len - 1,
                1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                kv_q8,
            );
            dev.sync()?;
            let t = Instant::now();
            for _ in 0..iters {
                attention::flash_attention(
                    dev,
                    &g_q,
                    &g_table,
                    &k_c,
                    &v_c,
                    &g_out,
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    stride_u32,
                    kv_q8,
                );
            }
            dev.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            if !kv_q8 {
                f16_ms = ms;
            }
            let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
            let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
            println!(
                "  ctx={ctx_len:<4} {} (baseline) | {ms:6.3} ms | {:6.2} MiB KV | {gbs:6.1} GB/s",
                if kv_q8 { "Q8_0" } else { "F16 " },
                kv_bytes / (1024.0 * 1024.0)
            );
        }

        // KV_Q4_H Barrier-Free (1-plane & 16-split Flash-Decoding)
        let stride_u32 = 17usize;
        let words = n_blocks * block_size * n_kv_heads * stride_u32;
        let k_c = dev.empty_u32(words);
        let v_c = dev.empty_u32(words);
        let g_out_rot = dev.empty_f32(n_heads * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        uma_quant_kernels::flash_attention_kv_q4h(
            dev,
            &g_q,
            &g_table,
            &k_c,
            &v_c,
            &g_out_rot,
            1,
            ctx_len - 1,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            stride_u32,
            scale,
        );
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            uma_quant_kernels::flash_attention_kv_q4h(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out_rot,
                1,
                ctx_len - 1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                scale,
            );
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
        let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
        println!(
            "  ctx={ctx_len:<4} KV_Q4_H (1-plane)| {ms:6.3} ms | {:6.2} MiB KV | {gbs:6.1} GB/s ({:.2}x vs F16)",
            kv_bytes / (1024.0 * 1024.0),
            f16_ms / ms
        );

        let n_splits = 16usize;
        let p_out = dev.empty_f32(n_heads * n_splits * head_dim);
        let p_ml = dev.empty_f32(n_heads * n_splits * 2);
        uma_quant_kernels::flash_attention_kv_q4h_split(
            dev,
            &g_q,
            &g_table,
            &k_c,
            &v_c,
            &p_out,
            &p_ml,
            &g_out_rot,
            1,
            ctx_len - 1,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            stride_u32,
            scale,
            n_splits,
        );
        dev.sync()?;
        let ts = Instant::now();
        for _ in 0..iters {
            uma_quant_kernels::flash_attention_kv_q4h_split(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &p_out,
                &p_ml,
                &g_out_rot,
                1,
                ctx_len - 1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                scale,
                n_splits,
            );
        }
        dev.sync()?;
        let ms_sp = ts.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let gbs_sp = (kv_bytes / (ms_sp / 1000.0)) / 1e9;
        println!(
            "  ctx={ctx_len:<4} KV_Q4_H (16-spl) | {ms_sp:6.3} ms | {:6.2} MiB KV | {gbs_sp:6.1} GB/s ({:.2}x vs F16)",
            kv_bytes / (1024.0 * 1024.0),
            f16_ms / ms_sp
        );
    }

    // ------------------------------------------------------------------------
    // Part E: MiniMax M3.1-Flash TP=2 MoE U3_TMAC_64 Baseline/Opt Roofline
    // ------------------------------------------------------------------------
    {
        let h = 6144usize;
        let d_ff = 1536usize;
        let n_exp = 128usize;
        let k_used = 4usize;
        let gu_bp_stride = d_ff * (h / 64) * 6;
        let gu_sc_stride = (d_ff / 4) * (h / 64);
        let dn_bp_stride = h * (d_ff / 64) * 6;
        let dn_sc_stride = (h / 4) * (d_ff / 64);
        let g_bp = dev.empty_u32(n_exp * gu_bp_stride);
        let g_sc = dev.empty_u32(n_exp * gu_sc_stride);
        let u_bp = dev.empty_u32(n_exp * gu_bp_stride);
        let u_sc = dev.empty_u32(n_exp * gu_sc_stride);
        let d_bp = dev.empty_u32(n_exp * dn_bp_stride);
        let d_sc = dev.empty_u32(n_exp * dn_sc_stride);

        let active_bytes_per_tok = (k_used
            * (2 * (gu_bp_stride + gu_sc_stride) + (dn_bp_stride + dn_sc_stride))
            * 4) as f64;
        println!(
            "\n--- Part E: MiniMax M3.1-Flash TP=2 MoE U3_TMAC_64 (h={h}, d_ff={d_ff}, E={n_exp}, k={k_used}) ---"
        );
        for batch in [1usize, 32usize, 128usize, 256usize] {
            let mut tids = Vec::with_capacity(batch * k_used);
            let mut tw = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for s in 0..k_used {
                    tids.push(((t * 17 + s * 31) % n_exp) as u32);
                    tw.push(0.5f32);
                }
            }
            let x_rot = dev.empty_f32(batch * h);
            let top_idx = dev.create_u32(&tids);
            let top_w = dev.create_f32(&tw);
            let act_sc = dev.empty_f32(batch * k_used * d_ff);
            let act_rot = dev.empty_f32(batch * k_used * d_ff);
            let out = dev.empty_f32(batch * h);
            let sh_out = dev.empty_f32(batch * h);

            dubu_kernels::moe::moe_forward_u3_tmac_64(
                dev,
                &g_bp,
                &g_sc,
                &u_bp,
                &u_sc,
                &d_bp,
                &d_sc,
                &x_rot,
                &top_idx,
                &top_w,
                &act_sc,
                &act_rot,
                Some(&sh_out),
                &out,
                batch,
                h,
                d_ff,
                k_used,
                1.702,
                7.0,
            );
            dev.sync()?;
            let tm = Instant::now();
            for _ in 0..iters {
                dubu_kernels::moe::moe_forward_u3_tmac_64(
                    dev,
                    &g_bp,
                    &g_sc,
                    &u_bp,
                    &u_sc,
                    &d_bp,
                    &d_sc,
                    &x_rot,
                    &top_idx,
                    &top_w,
                    &act_sc,
                    &act_rot,
                    Some(&sh_out),
                    &out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    1.702,
                    7.0,
                );
            }
            dev.sync()?;
            let ms = tm.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let eff_bytes = active_bytes_per_tok * (batch as f64);
            let gbs = (eff_bytes / (ms / 1000.0)) / 1e9;
            let est_57l_ms = ms * 57.0;
            let eff_tps = (batch as f64) / (est_57l_ms / 1000.0);
            println!(
                "  moe_u3_tmac_64 B={batch:<3} | {ms:6.3} ms | {gbs:6.1} GB/s ({:5.1}%) | 57L est={est_57l_ms:6.2} ms ({eff_tps:5.1} tok/s)",
                (gbs / peak_bw) * 100.0,
            );
        }

        // Also standalone gemm_u3_tmac_64 at [1536 x 6144] B=1, B=32
        let gx = dev.empty_f32(32 * h);
        let gout = dev.empty_f32(32 * d_ff);
        for batch in [1usize, 32usize] {
            uma_quant_kernels::gemm_u3_tmac_64(dev, &g_bp, &g_sc, &gx, &gout, batch, d_ff, h);
            dev.sync()?;
            let tg = Instant::now();
            for _ in 0..iters {
                uma_quant_kernels::gemm_u3_tmac_64(dev, &g_bp, &g_sc, &gx, &gout, batch, d_ff, h);
            }
            dev.sync()?;
            let ms = tg.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let bytes = ((gu_bp_stride + gu_sc_stride) * 4 + batch * (h + d_ff) * 4) as f64;
            let gbs = (bytes / (ms / 1000.0)) / 1e9;
            println!("  gemm_u3_tmac_64 [1536x6144] B={batch:<2} | {ms:6.3} ms | {gbs:6.1} GB/s");
        }
        // Also measure U_PROG24_full [12288x6144] B=128 (shared/dense/attn prefill proxy)
        let pr = 12288usize;
        let pc = 6144usize;
        let p_u32 = (pr.div_ceil(2) * 2) * (pc / 32) * 2;
        let p_sc_u32 = pr.div_ceil(2) * (pc / 32);
        let p_hi = dev.empty_u32(p_u32);
        let p_lo = dev.empty_u32(p_u32);
        let p_sc = dev.empty_u32(p_sc_u32);
        let p_gx = dev.empty_f32(128 * pc);
        let p_go = dev.empty_f32(128 * pr);
        let use_dp4a_gemm = dev.supports_native_dp4a && !dev.supports_cmma_f16_f32;
        let p_xq8_qs = dev.empty_u32((128 * pc / 4).max(4));
        let p_xq8_sc = dev.empty_f32((128 * pc / 32).max(1));
        if use_dp4a_gemm {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, &p_gx, &p_xq8_qs, &p_xq8_sc, 128 * pc);
            uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
            );
        } else {
            uma_quant_kernels::gemm_uprog24_full(
                dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
            );
        }
        dev.sync()?;
        let tp = Instant::now();
        for _ in 0..iters {
            if use_dp4a_gemm {
                uma_quant_kernels::fwht_rows_block32_q8_1(
                    dev,
                    &p_gx,
                    &p_xq8_qs,
                    &p_xq8_sc,
                    128 * pc,
                );
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                    dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
                );
            } else {
                uma_quant_kernels::gemm_uprog24_full(
                    dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
                );
            }
        }
        dev.sync()?;
        let tp_ms = tp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tp_bytes = ((p_u32 * 2 + p_sc_u32) * 4) as f64;
        println!(
            "  uprog24_full [12288x6144] B=128 | {tp_ms:6.3} ms | eff_bw={:6.1} GB/s ({:5.1} tok/s eq)",
            (tp_bytes / (tp_ms / 1000.0)) / 1e9,
            128.0 / (tp_ms / 1000.0)
        );
    }

    Ok(())
}

#[cfg(test)]
mod launch_tests {
    use super::*;

    #[test]
    fn accepts_appliance_commands_and_existing_serve_form() -> Result<()> {
        let common = [
            "--dist-mode",
            "pp",
            "--world-size",
            "2",
            "--transport",
            "usb4",
            "--bootstrap",
            "10.1.0.1:42100",
            "--layer-split",
            "14,14",
        ];
        let direct = Cli::try_parse_from(["dubu", "serve", "--model", "fixture.gguf", "--lazy"])?;
        assert!(matches!(
            direct.command,
            Commands::Serve {
                model: Some(_),
                lazy: true,
                ..
            }
        ));
        let head = Cli::try_parse_from(
            [
                "dubu",
                "--backend",
                "hip",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "13305",
                "--catalog",
                "native-models.json",
                "--rank",
                "0",
            ]
            .into_iter()
            .chain(common),
        )?;
        let Commands::Serve {
            dist,
            catalog: Some(_),
            model: None,
            ..
        } = head.command
        else {
            anyhow::bail!("head did not select the native catalog");
        };
        assert_eq!(dist.to_config()?.layer_split, Some(vec![14, 14]));
        let worker = Cli::try_parse_from(
            [
                "dubu",
                "--backend",
                "hip",
                "worker",
                "--model",
                "fixture.gguf",
                "--ctx",
                "2048",
                "--kv-dtype",
                "q8_0",
                "--rank",
                "1",
            ]
            .into_iter()
            .chain(common),
        )?;
        assert!(matches!(
            worker.command,
            Commands::Worker {
                dist: DistArgs { rank: 1, .. },
                ..
            }
        ));
        assert!(Cli::try_parse_from(["dubu", "serve"]).is_err());
        assert!(
            Cli::try_parse_from(["dubu", "serve", "--catalog", "a.json", "--model", "a.gguf"])
                .is_err()
        );
        let ssd_cli = Cli::try_parse_from([
            "dubu",
            "run",
            "--model",
            "fixture.gguf",
            "--prompt",
            "hi",
            "--ssd-offload",
            "ssd",
            "--ssd-cache-mb",
            "512",
            "--ssd-io-threads",
            "8",
            "--no-direct-io",
            "--kv-spill-dir",
            "/tmp/kv",
            "--kv-spill-max-mb",
            "2048",
        ])?;
        let Commands::Run { ssd, .. } = ssd_cli.command else {
            anyhow::bail!("expected Run command");
        };
        let cfg = ssd.to_config()?;
        assert_eq!(cfg.mode, SsdOffloadMode::ForceSsd);
        assert_eq!(cfg.dram_cache_bytes, 512 * 1024 * 1024);
        assert_eq!(cfg.io_threads, 8);
        assert!(!cfg.use_direct_io);
        assert_eq!(cfg.kv_spill_dir, Some(PathBuf::from("/tmp/kv")));
        assert_eq!(cfg.kv_spill_max_bytes, 2048 * 1024 * 1024);

        let stack_cli = Cli::try_parse_from([
            "dubu",
            "--config",
            "stack.json",
            "serve",
            "--model",
            "fixture.gguf",
            "--max-concurrent",
            "12",
            "--max-loaded-models",
            "3",
            "--request-timeout",
            "600",
            "--max-batch",
            "256",
            "--npu-vendor",
            "qualcomm",
            "--npu-min-speedup",
            "1.25",
            "--npu-max-fallbacks",
            "5",
            "--npu-max-cache-mb",
            "1024",
            "--npu-max-jobs",
            "4",
        ])?;
        assert_eq!(stack_cli.config, Some(PathBuf::from("stack.json")));
        let Commands::Serve {
            max_concurrent,
            max_loaded_models,
            request_timeout,
            max_batch,
            npu,
            ..
        } = stack_cli.command
        else {
            anyhow::bail!("expected Serve command");
        };
        assert_eq!(max_concurrent, Some(12));
        assert_eq!(max_loaded_models, Some(3));
        assert_eq!(request_timeout, Some(600));
        assert_eq!(max_batch, Some(256));
        let mut npu_cfg = NpuOffloadConfig {
            draft_tokens: 6,
            prefill_min_batch: 32,
            ..NpuOffloadConfig::default()
        };
        npu.apply_to(&mut npu_cfg)?;
        assert_eq!(npu_cfg.preferred_vendor, Some(NpuVendor::QualcommHexagon));
        assert_eq!(npu_cfg.draft_tokens, 6);
        assert_eq!(npu_cfg.prefill_min_batch, 32);
        assert_eq!(npu_cfg.min_speedup_ratio, 1.25);
        assert_eq!(npu_cfg.max_consecutive_fallbacks, 5);
        assert_eq!(npu_cfg.max_cache_bytes, 1024 * 1024 * 1024);
        assert_eq!(npu_cfg.max_concurrent_jobs, 4);

        let cfg_cmd = Cli::try_parse_from(["dubu", "config", "--json"])?;
        assert!(matches!(cfg_cmd.command, Commands::Config { json: true }));

        let hetero_cli = Cli::try_parse_from([
            "dubu",
            "--backend",
            "auto",
            "serve",
            "--model",
            "fixture.gguf",
            "--dist-mode",
            "auto",
            "--transport",
            "auto",
            "--layer-split",
            "auto",
            "--hetero-policy",
            "memory",
            "--world-size",
            "3",
            "--rank",
            "0",
        ])?;
        let Commands::Serve { dist, .. } = hetero_cli.command else {
            anyhow::bail!("expected Serve command");
        };
        let hetero_cfg = dist.to_config()?;
        assert_eq!(hetero_cfg.mode, ParallelMode::Auto);
        assert_eq!(hetero_cfg.transport, TransportKind::Auto);
        assert_eq!(hetero_cfg.layer_split, None);
        assert_eq!(hetero_cfg.hetero_policy, HeteroPolicy::Memory);
        assert_eq!(hetero_cfg.world_size, 3);
        Ok(())
    }
}
