use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use dubu_bench::behavioral::RulerConfig;
use dubu_bench::corpora::{default_greedy_prompts, resolve_corpora};
use dubu_bench::external::{ingest_evalplus, ingest_livecodebench, ingest_lm_eval};
use dubu_bench::gate::{GatePolicy, GatePreset, ProvenanceCheckOptions, compare_runs};
use dubu_bench::layer_bench::{
    EvalScope, LayerBenchConfig, LayerSelection, resolve_act_prompt_tokens,
    snapshot_layer_activations,
};
use dubu_bench::logits::LogitStorageMode;
use dubu_bench::pareto::compute_memory_matched_pareto_frontier;
use dubu_bench::perf::PerfConfig;
use dubu_bench::quant_metrics::{QuantEvalConfig, snapshot_reference_logits};
use dubu_bench::report::{
    load_json, render_comparison_markdown, render_frontier_markdown, render_run_markdown,
    save_json, write_markdown,
};
use dubu_bench::schema::{BenchmarkRun, SloConfig};
use dubu_bench::target::{HttpEndpointKind, HttpOpenAiTarget, NativeEngineTarget, Target};
use dubu_bench::{PipelineConfig, PipelineTiers, run_pipeline};
use dubu_dist::DistConfig;
use dubu_engine::{Engine, EngineConfig};
use dubu_kernels::{BackendPreference, Device};
use dubu_kv::KvDType;
use dubu_models::LoadOptions;

use crate::{DistArgs, SsdOffloadArgs, parse_kv_dtype};

#[derive(Subcommand)]
pub enum EvalAction {
    /// Run the benchmark pipeline (full-model, partial-model, or per-layer scope)
    Run(Box<EvalRunArgs>),
    /// Benchmark isolated layers, sub-model slices, or operator breakdowns for dev optimization
    Layers(Box<EvalLayersArgs>),
    /// Capture a portable .dubu-act per-layer hidden-state reference snapshot
    SnapshotActs(Box<SnapshotActsArgs>),
    /// Capture a portable .dubu-log reference snapshot from a baseline model
    SnapshotLogits(Box<SnapshotLogitsArgs>),
    /// Compare baseline and candidate benchmark runs against a promotion gate
    Compare(CompareArgs),
    /// Compute the multi-objective Pareto frontier across 2+ benchmark run artifacts
    Frontier(FrontierArgs),
    /// Ingest external harness results (lm-eval, EvalPlus, LiveCodeBench) into a run JSON
    Ingest(IngestArgs),
}

#[derive(Args)]
pub struct EvalRunArgs {
    /// Local GGUF or .dubu model path (native dubu-engine target)
    #[arg(short = 'm', long)]
    pub model: Option<PathBuf>,
    /// HTTP OpenAI/llama.cpp server base URL (e.g. http://127.0.0.1:13828)
    #[arg(long)]
    pub endpoint: Option<String>,
    /// Model ID sent to HTTP endpoint
    #[arg(long, default_value = "default")]
    pub model_id: String,
    /// Optional Bearer API key for HTTP endpoint
    #[arg(long)]
    pub api_key: Option<String>,
    /// HTTP endpoint protocol: openai or llama-cpp
    #[arg(long, default_value = "openai")]
    pub endpoint_kind: String,
    /// Human-readable label for this candidate run
    #[arg(long)]
    pub label: Option<String>,
    /// Comma-separated tiers to run: all, or subset of perf,quant,behavioral,layers
    #[arg(long, default_value = "all")]
    pub tiers: String,
    /// Execution scope: full, partial, or layer
    #[arg(long, default_value = "full")]
    pub scope: String,
    /// Layer selection when scoping/profiling: all, 5, 0,1,15, or 0..4 / 0..=3
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// Fast partial weight loading: only load first K layers from GGUF/.dubu
    #[arg(long)]
    pub load_layers: Option<usize>,
    /// Collect per-operator GPU timing breakdown on selected layers (sync_profile)
    #[arg(long, default_value_t = false)]
    pub profile_layers: bool,
    /// Comma-separated KV positions for scoped layer/partial timing
    #[arg(long, default_value = "0,512,2048")]
    pub kv_positions: String,
    /// Comma-separated batch sizes for scoped layer/partial timing
    #[arg(long, default_value = "1")]
    pub batch_sizes: String,
    /// Timed iterations per scoped layer/partial cell
    #[arg(long, default_value_t = 20)]
    pub layer_iters: usize,
    /// Include embedding lookup in scoped layer/partial pass
    #[arg(long, default_value_t = false)]
    pub include_embed: bool,
    /// Exclude embedding lookup in scoped layer/partial pass
    #[arg(long, default_value_t = false)]
    pub no_embed: bool,
    /// Include final RMSNorm + LM head in scoped layer/partial pass
    #[arg(long, default_value_t = false)]
    pub include_head: bool,
    /// Exclude final RMSNorm + LM head in scoped layer/partial pass
    #[arg(long, default_value_t = false)]
    pub no_head: bool,
    /// Save per-layer hidden activations (.dubu-act) while running
    #[arg(long)]
    pub save_acts: Option<PathBuf>,
    /// Reference .dubu-act snapshot for per-layer cosine/Rel-L2/SQNR drift scoring
    #[arg(long)]
    pub ref_acts: Option<PathBuf>,
    /// Context length capacity for native engine (or declared max_context_len for HTTP)
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    /// KV cache dtype (f16, q8, q4, k4v3, k4v2)
    #[arg(long, default_value = "q8")]
    pub kv_dtype: String,
    /// Disable UMA SoA repacking
    #[arg(long, default_value_t = false)]
    pub no_repack: bool,
    /// Comma-separated prompt lengths for Tier-1 perf sweep
    #[arg(long, default_value = "512,2048,8192")]
    pub ctx_sweep: String,
    /// Decode tokens per performance request
    #[arg(long, default_value_t = 64)]
    pub decode_tokens: usize,
    /// Comma-separated concurrency levels (HTTP targets)
    #[arg(long, default_value = "1")]
    pub concurrency: String,
    /// Repeats per performance cell
    #[arg(long, default_value_t = 2)]
    pub repeats: usize,
    /// SLO threshold for TTFT (ms)
    #[arg(long, default_value_t = 500.0)]
    pub slo_ttft_ms: f64,
    /// SLO threshold for ITL P95 (ms)
    #[arg(long, default_value_t = 50.0)]
    pub slo_itl_p95_ms: f64,
    /// SLO threshold for TPOT (ms)
    #[arg(long, default_value_t = 40.0)]
    pub slo_tpot_ms: f64,
    /// Comma-separated domain=path corpora specs (defaults to built-in multi-domain corpora)
    #[arg(long)]
    pub corpora: Option<String>,
    /// Evaluation chunks per domain
    #[arg(long, default_value_t = 4)]
    pub chunks: usize,
    /// Token window size per chunk
    #[arg(long, default_value_t = 512)]
    pub chunk_size: usize,
    /// Stride between consecutive chunks
    #[arg(long, default_value_t = 256)]
    pub stride: usize,
    /// Reference .dubu-log snapshot for exact KLD / JSD / Top-1 flip scoring
    #[arg(long)]
    pub ref_logits: Option<PathBuf>,
    /// Optionally save this run's .dubu-log snapshot while evaluating
    #[arg(long)]
    pub save_logits: Option<PathBuf>,
    /// Storage mode for --save-logits: topk or full-f16
    #[arg(long, default_value = "topk")]
    pub logits_mode: String,
    /// Top-K size when --logits-mode=topk
    #[arg(long, default_value_t = 64)]
    pub logits_topk: u16,
    /// Max tokens for greedy trajectory agreement prompts
    #[arg(long, default_value_t = 32)]
    pub greedy_tokens: usize,
    /// Comma-separated RULER long-context lengths
    #[arg(long, default_value = "512,2048,8192")]
    pub ruler_lengths: String,
    /// Comma-separated RULER needle depth percentages
    #[arg(long, default_value = "10,50,90")]
    pub ruler_depths: String,
    /// Deterministic RULER RNG seed
    #[arg(long, default_value_t = 2026)]
    pub ruler_seed: u64,
    /// Skip RULER long-context tests inside behavioral tier
    #[arg(long, default_value_t = false)]
    pub skip_ruler: bool,
    /// Skip SHA-256 hashing of large local model files
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,
    /// Optional EleutherAI lm-eval JSON result to attach
    #[arg(long)]
    pub ingest_lm_eval: Option<PathBuf>,
    /// Optional EvalPlus eval_results.json to attach
    #[arg(long)]
    pub ingest_evalplus: Option<PathBuf>,
    /// Optional LiveCodeBench JSON to attach
    #[arg(long)]
    pub ingest_livecodebench: Option<PathBuf>,
    /// Output path for BenchmarkRun JSON artifact
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    /// Optional Markdown summary output path
    #[arg(long)]
    pub markdown: Option<PathBuf>,
    /// Optional max batch capacity override (defaults to resolved StackConfig)
    #[arg(long)]
    pub max_batch: Option<usize>,
    #[arg(long, default_value_t = false)]
    pub speculative_ngram: bool,
    #[arg(long, default_value_t = false)]
    pub speculative_mtp: bool,
    #[arg(long, default_value_t = false)]
    pub speculative_self_draft: bool,
    #[arg(long, default_value_t = 0)]
    pub speculative_k: usize,
    /// Override active experts-per-token verification budget during speculative MoE drafting
    #[arg(long)]
    pub moe_spec_expert_budget: Option<usize>,
    /// Fast throughput probe via dubu-bench microbenchmark instead of full 4-tier pipeline
    #[arg(long, default_value_t = false)]
    pub quick: bool,
    /// Enable detailed per-operator profiling when `--quick` is set
    #[arg(long, default_value_t = false)]
    pub profile: bool,
    /// Decode batch size when `--quick` is set
    #[arg(long, default_value_t = 1)]
    pub batch_decode: usize,
    /// Prompt length override when `--quick` is set
    #[arg(long)]
    pub prompt_len: Option<usize>,
    /// Generated token length override when `--quick` is set
    #[arg(long)]
    pub gen_len: Option<usize>,
    #[command(flatten)]
    pub ssd: SsdOffloadArgs,
    #[command(flatten)]
    pub dist: DistArgs,
    #[command(flatten)]
    pub engram: crate::args::EngramGraftCliArgs,
}

#[derive(Args)]
pub struct EvalLayersArgs {
    /// Local GGUF or .dubu model path (native dubu-engine target)
    #[arg(short = 'm', long)]
    pub model: PathBuf,
    /// Human-readable label for this run
    #[arg(long)]
    pub label: Option<String>,
    /// Execution scope: layer (individual per-layer cells), partial (selected slice), or full
    #[arg(long, default_value = "layer")]
    pub scope: String,
    /// Layer selection: all, 5, 0,1,15, or 0..4 / 0..=3
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// Fast partial weight loading: only load first K layers from GGUF/.dubu
    #[arg(long)]
    pub load_layers: Option<usize>,
    /// Comma-separated KV positions to sweep
    #[arg(long, default_value = "0,512,2048")]
    pub kv_positions: String,
    /// Comma-separated batch sizes (tokens per forward)
    #[arg(long, default_value = "1")]
    pub batch_sizes: String,
    /// Warmup iterations per cell
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    /// Timed iterations per cell
    #[arg(long, default_value_t = 20)]
    pub iters: usize,
    /// Skip the extra synced per-operator breakdown pass
    #[arg(long, default_value_t = false)]
    pub no_profile: bool,
    /// Include embedding lookup in forward pass
    #[arg(long, default_value_t = false)]
    pub include_embed: bool,
    /// Exclude embedding lookup in forward pass
    #[arg(long, default_value_t = false)]
    pub no_embed: bool,
    /// Include final RMSNorm + LM head in forward pass
    #[arg(long, default_value_t = false)]
    pub include_head: bool,
    /// Exclude final RMSNorm + LM head in forward pass
    #[arg(long, default_value_t = false)]
    pub no_head: bool,
    /// Save per-layer hidden activations (.dubu-act)
    #[arg(long)]
    pub save_acts: Option<PathBuf>,
    /// Compare against a reference .dubu-act activation snapshot
    #[arg(long)]
    pub ref_acts: Option<PathBuf>,
    /// Context length capacity for native engine
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    /// KV cache dtype (f16, q8, q4, k4v3, k4v2)
    #[arg(long, default_value = "q8")]
    pub kv_dtype: String,
    /// Disable UMA SoA repacking
    #[arg(long, default_value_t = false)]
    pub no_repack: bool,
    /// Skip SHA-256 hashing of large local model files
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,
    /// Output path for BenchmarkRun JSON artifact (compatible with `dubu bench compare`)
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    /// Optional Markdown report path
    #[arg(long)]
    pub markdown: Option<PathBuf>,
    /// Optional max batch capacity override (defaults to resolved DubuConfig)
    #[arg(long)]
    pub max_batch: Option<usize>,
    /// Override active experts-per-token verification budget during speculative MoE drafting
    #[arg(long)]
    pub moe_spec_expert_budget: Option<usize>,
    #[command(flatten)]
    pub ssd: SsdOffloadArgs,
    #[command(flatten)]
    pub dist: DistArgs,
}

#[derive(Args)]
pub struct SnapshotActsArgs {
    /// Local GGUF or .dubu reference model path
    #[arg(short = 'm', long)]
    pub model: PathBuf,
    /// Human-readable label for snapshot header
    #[arg(long)]
    pub label: Option<String>,
    /// Layers to capture: all, 5, 0,1,15, or 0..4 / 0..=3
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// Fast partial weight loading: only load first K layers
    #[arg(long)]
    pub load_layers: Option<usize>,
    /// Optional prompt text to feed for activation capture
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    #[arg(long, default_value = "q8")]
    pub kv_dtype: String,
    #[arg(long, default_value_t = false)]
    pub no_repack: bool,
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,
    #[arg(short = 'o', long)]
    pub output: PathBuf,
    /// Optional max batch capacity override (defaults to resolved DubuConfig)
    #[arg(long)]
    pub max_batch: Option<usize>,
    /// Override active experts-per-token verification budget during speculative MoE drafting
    #[arg(long)]
    pub moe_spec_expert_budget: Option<usize>,
    #[command(flatten)]
    pub ssd: SsdOffloadArgs,
    #[command(flatten)]
    pub dist: DistArgs,
}

#[derive(Args)]
pub struct SnapshotLogitsArgs {
    #[arg(short = 'm', long)]
    pub model: PathBuf,
    #[arg(long)]
    pub label: Option<String>,
    #[arg(long, default_value_t = 4096)]
    pub ctx: usize,
    #[arg(long, default_value = "q8")]
    pub kv_dtype: String,
    #[arg(long, default_value_t = false)]
    pub no_repack: bool,
    #[arg(long)]
    pub corpora: Option<String>,
    #[arg(long, default_value_t = 4)]
    pub chunks: usize,
    #[arg(long, default_value_t = 512)]
    pub chunk_size: usize,
    #[arg(long, default_value_t = 256)]
    pub stride: usize,
    #[arg(long, default_value = "topk")]
    pub mode: String,
    #[arg(long, default_value_t = 64)]
    pub topk: u16,
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,
    #[arg(short = 'o', long)]
    pub output: PathBuf,
    /// Optional max batch capacity override (defaults to resolved DubuConfig)
    #[arg(long)]
    pub max_batch: Option<usize>,
    /// Override active experts-per-token verification budget during speculative MoE drafting
    #[arg(long)]
    pub moe_spec_expert_budget: Option<usize>,
    #[command(flatten)]
    pub ssd: SsdOffloadArgs,
    #[command(flatten)]
    pub dist: DistArgs,
    #[command(flatten)]
    pub engram: crate::args::EngramGraftCliArgs,
}

#[derive(Args)]
pub struct CompareArgs {
    #[arg(long)]
    pub baseline: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    /// Gate preset: strict-quant, prod-4bit, sub4bit-quant, kv-quant, engine-parity
    #[arg(long, default_value = "strict-quant")]
    pub preset: String,
    /// Optional custom GatePolicy JSON file overriding --preset
    #[arg(long)]
    pub gate_policy: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub allow_kv_change: bool,
    #[arg(long, default_value_t = false)]
    pub allow_engine_change: bool,
    #[arg(long, default_value_t = false)]
    pub allow_backend_change: bool,
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub markdown: Option<PathBuf>,
}

#[derive(Args)]
pub struct FrontierArgs {
    /// Two or more BenchmarkRun JSON artifacts
    #[arg(required = true)]
    pub runs: Vec<PathBuf>,
    /// Include KV cache + scratch (`total_resident_bytes`) in the Pareto size objective
    #[arg(long, default_value_t = false)]
    pub include_kv: bool,
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub markdown: Option<PathBuf>,
}

#[derive(Args)]
pub struct IngestArgs {
    #[arg(long)]
    pub run: PathBuf,
    #[arg(long)]
    pub lm_eval: Option<PathBuf>,
    #[arg(long)]
    pub evalplus: Option<PathBuf>,
    #[arg(long)]
    pub livecodebench: Option<PathBuf>,
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
}

#[allow(dead_code)]
pub fn run_eval_command(
    action: EvalAction,
    backend_arg: &str,
    config_path: Option<&Path>,
) -> Result<()> {
    match action {
        EvalAction::Compare(args) => cmd_compare(args),
        EvalAction::Frontier(args) => cmd_frontier(args),
        EvalAction::Ingest(args) => cmd_ingest(args),
        EvalAction::SnapshotLogits(args) => {
            let pref = BackendPreference::parse(backend_arg)?;
            let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
            cmd_snapshot_logits(dev, *args, config_path, &[], None)
        }
        EvalAction::SnapshotActs(args) => {
            let pref = BackendPreference::parse(backend_arg)?;
            let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
            cmd_snapshot_acts(dev, *args, config_path, &[], None)
        }
        EvalAction::Layers(args) => cmd_layers(*args, backend_arg, config_path, &[], None),
        EvalAction::Run(args) => cmd_run_eval(*args, backend_arg, config_path, &[], None),
    }
}

pub(crate) fn cmd_run_eval(
    args: EvalRunArgs,
    backend_arg: &str,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    if args.quick {
        let model_path = args.model.clone().context("--quick requires -m <model>")?;
        let pref = BackendPreference::parse(backend_arg)?;
        let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
        let (mut stack, _, _) =
            crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
        args.ssd.apply_to(&mut stack.ssd)?;
        stack.engine.ctx = args.ctx;
        if let Some(b) = args.max_batch {
            stack.engine.max_batch = b;
        }
        let kv_dtype = parse_kv_dtype(&args.kv_dtype)?;
        let speculative = dubu_engine::SpeculativeConfig {
            strategy: if args.speculative_mtp {
                dubu_engine::DraftStrategyKind::Mtp
            } else if args.speculative_ngram {
                dubu_engine::DraftStrategyKind::Ngram
            } else if args.speculative_self_draft {
                dubu_engine::DraftStrategyKind::SelfDraft
            } else {
                dubu_engine::DraftStrategyKind::Off
            },
            k: args.speculative_k,
            expert_budget: args.moe_spec_expert_budget,
        };
        return dubu_bench::micro::run_model_bench(
            dev,
            &dubu_bench::micro::ModelBenchRequest {
                model_path,
                repack_soa: !args.no_repack,
                profile: args.profile,
                kv_dtype,
                batch_decode: args.batch_decode,
                prompt_len: args.prompt_len,
                gen_len: args.gen_len,
                speculative,
                dist_cfg: args.dist.to_config()?,
                loras: Vec::new(),
                engram_graft: args.engram.to_spec()?,
            },
            &stack,
        );
    }
    if args.model.is_none() && args.endpoint.is_none() {
        bail!("either -m <model> or --endpoint <http://...> must be specified");
    }
    if args.model.is_some() && args.endpoint.is_some() {
        bail!("specify either -m <model> or --endpoint <http://...>, not both");
    }

    if args.model.is_none() && args.load_layers.is_some() {
        bail!("--load-layers is only supported for native GGUF/.uma models (-m)");
    }

    let scope = EvalScope::parse(&args.scope)?;
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let include_embed = resolve_tri_flag(args.include_embed, args.no_embed, "embed")?;
    let include_lm_head = resolve_tri_flag(args.include_head, args.no_head, "head")?;
    let kv_positions = parse_usize_list(&args.kv_positions)?;
    let batch_sizes = parse_usize_list(&args.batch_sizes)?;

    let mut tiers = PipelineTiers::parse(&args.tiers)?;
    let has_layer_flags = args.profile_layers
        || args.save_acts.is_some()
        || args.ref_acts.is_some()
        || args.load_layers.is_some()
        || !matches!(layer_selection, LayerSelection::All);
    if args.tiers.trim().eq_ignore_ascii_case("all")
        && (!matches!(scope, EvalScope::Full) || args.load_layers.is_some())
    {
        tiers = PipelineTiers {
            perf: false,
            quant: false,
            behavioral: false,
            layers: true,
        };
    } else if has_layer_flags {
        tiers.layers = true;
    }

    let ctx_sweep = parse_usize_list(&args.ctx_sweep)?;
    let concurrency_levels = parse_usize_list(&args.concurrency)?;
    let ruler_lengths = parse_usize_list(&args.ruler_lengths)?;
    let ruler_depths = parse_usize_list(&args.ruler_depths)?;
    let corpus_specs = parse_corpus_specs(args.corpora.as_deref())?;
    let corpora = resolve_corpora(&corpus_specs)?;
    let storage_mode = parse_logit_mode(&args.logits_mode, args.logits_topk)?;

    let mut external_results = Vec::new();
    if let Some(ref p) = args.ingest_lm_eval {
        external_results.push(ingest_lm_eval(p)?);
    }
    if let Some(ref p) = args.ingest_evalplus {
        external_results.push(ingest_evalplus(p)?);
    }
    if let Some(ref p) = args.ingest_livecodebench {
        external_results.push(ingest_livecodebench(p)?);
    }

    let load_layers = args.load_layers;
    let cfg = PipelineConfig {
        tiers,
        perf: PerfConfig {
            ctx_sweep,
            decode_tokens: args.decode_tokens,
            concurrency_levels,
            repeats: args.repeats,
            warmup_tokens: 16,
            slo: SloConfig {
                ttft_ms: args.slo_ttft_ms,
                itl_p95_ms: args.slo_itl_p95_ms,
                tpot_ms: args.slo_tpot_ms,
            },
        },
        quant: QuantEvalConfig {
            chunks_per_domain: args.chunks,
            chunk_size: args.chunk_size,
            stride: args.stride,
            greedy_max_tokens: args.greedy_tokens,
            storage_mode,
        },
        ruler: RulerConfig {
            lengths: ruler_lengths,
            depths_pct: ruler_depths,
            seed: args.ruler_seed,
            enabled: !args.skip_ruler,
        },
        corpora,
        greedy_prompts: default_greedy_prompts(),
        ref_logits_path: args.ref_logits,
        save_logits_path: args.save_logits,
        external_results,
        layer_bench: Some(LayerBenchConfig {
            scope,
            layer_selection,
            load_layers,
            batch_sizes,
            kv_positions,
            warmup_iters: 3,
            iters: args.layer_iters,
            include_embed,
            include_lm_head,
            sync_profile: args.profile_layers || matches!(scope, EvalScope::Layer),
            save_acts_path: args.save_acts,
            ref_acts_path: args.ref_acts,
            act_prompt_tokens: None,
        }),
    };

    let rt = tokio::runtime::Handle::current();
    let run = if let Some(model_path) = args.model {
        let pref = BackendPreference::parse(backend_arg)?;
        let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
        let (mut stack, _, _npu) =
            crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
        args.ssd.apply_to(&mut stack.ssd)?;
        let kv_dtype = parse_kv_dtype(&args.kv_dtype)?;
        let dist_cfg: DistConfig = args.dist.to_config()?;
        let eff_max_batch = args.max_batch.unwrap_or(stack.engine.max_batch).max(1);
        let label = args.label.unwrap_or_else(|| {
            model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("uma-native")
                .to_owned()
        });
        let engine = Arc::new(Engine::load_dist_scoped(
            dev,
            &model_path,
            EngineConfig {
                load_options: LoadOptions {
                    repack_soa: !args.no_repack,
                    ssd_offload: stack.ssd,
                    ..LoadOptions::default()
                },
                max_context_len: args.ctx,
                kv_dtype,
                max_batch: eff_max_batch,
                moe_spec_expert_budget: args.moe_spec_expert_budget,
                npu_offload: stack.npu,
                memory_tiers: stack.memory,
                reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                loras: Vec::new(),
                engram_graft: args.engram.to_spec()?,
            },
            &dist_cfg,
            load_layers,
        )?);
        if crate::run_if_worker_rank(&engine, &dist_cfg)? {
            return Ok(());
        }
        let nat = NativeEngineTarget::new(
            engine.clone(),
            label,
            model_path,
            !args.no_repack,
            format!("{:?}", dist_cfg.mode),
            dist_cfg.world_size,
            Some(dist_cfg.transport.as_str().to_owned()),
            !args.skip_model_hash,
        )?
        .with_speculative(dubu_engine::SpeculativeConfig {
            strategy: if args.speculative_mtp {
                dubu_engine::DraftStrategyKind::Mtp
            } else if args.speculative_ngram {
                dubu_engine::DraftStrategyKind::Ngram
            } else if args.speculative_self_draft {
                dubu_engine::DraftStrategyKind::SelfDraft
            } else {
                dubu_engine::DraftStrategyKind::Off
            },
            k: args.speculative_k,
            expert_budget: args.moe_spec_expert_budget,
        });
        let target = Target::Native(&nat);
        let res = tokio::task::block_in_place(|| rt.block_on(run_pipeline(&target, &cfg)))?;
        let _ = engine.shutdown_workers();
        res
    } else {
        let endpoint = args.endpoint.expect("checked above");
        let kind = HttpEndpointKind::parse(&args.endpoint_kind)?;
        let label = args.label.unwrap_or_else(|| args.model_id.clone());
        let http = HttpOpenAiTarget::new(
            endpoint,
            args.model_id,
            label,
            args.api_key,
            kind,
            args.ctx,
            Some(args.kv_dtype),
        )?;
        let target = Target::Http(&http);
        tokio::task::block_in_place(|| rt.block_on(run_pipeline(&target, &cfg)))?
    };

    if let Some(ref out_path) = args.output {
        save_json(out_path, &run)?;
        println!("wrote benchmark artifact: {}", out_path.display());
    }
    let md = render_run_markdown(&run);
    if let Some(ref md_path) = args.markdown {
        write_markdown(md_path, &md)?;
        println!("wrote markdown report   : {}", md_path.display());
    }
    println!("{md}");
    Ok(())
}

pub(crate) fn cmd_layers(
    args: EvalLayersArgs,
    backend_arg: &str,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let scope = EvalScope::parse(&args.scope)?;
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let include_embed = resolve_tri_flag(args.include_embed, args.no_embed, "embed")?;
    let include_lm_head = resolve_tri_flag(args.include_head, args.no_head, "head")?;
    let kv_positions = parse_usize_list(&args.kv_positions)?;
    let batch_sizes = parse_usize_list(&args.batch_sizes)?;
    let kv_dtype = parse_kv_dtype(&args.kv_dtype)?;
    let dist_cfg = args.dist.to_config()?;

    let pref = BackendPreference::parse(backend_arg)?;
    let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    args.ssd.apply_to(&mut stack.ssd)?;
    let eff_max_batch = args.max_batch.unwrap_or(stack.engine.max_batch).max(1);
    let label = args.label.unwrap_or_else(|| {
        args.model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("uma-layers")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist_scoped(
        dev,
        &args.model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: !args.no_repack,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: args.ctx,
            kv_dtype,
            max_batch: eff_max_batch,
            npu_offload: stack.npu,
            memory_tiers: stack.memory,
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            loras: Vec::new(),
            ..EngineConfig::default()
        },
        &dist_cfg,
        args.load_layers,
    )?);
    if crate::run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let nat = NativeEngineTarget::new(
        engine.clone(),
        label,
        args.model,
        !args.no_repack,
        format!("{:?}", dist_cfg.mode),
        dist_cfg.world_size,
        Some(dist_cfg.transport.as_str().to_owned()),
        !args.skip_model_hash,
    )?;
    let cfg = PipelineConfig {
        tiers: PipelineTiers {
            perf: false,
            quant: false,
            behavioral: false,
            layers: true,
        },
        perf: PerfConfig::default(),
        quant: QuantEvalConfig::default(),
        ruler: RulerConfig {
            enabled: false,
            ..Default::default()
        },
        corpora: Vec::new(),
        greedy_prompts: Vec::new(),
        ref_logits_path: None,
        save_logits_path: None,
        external_results: Vec::new(),
        layer_bench: Some(LayerBenchConfig {
            scope,
            layer_selection,
            load_layers: args.load_layers,
            batch_sizes,
            kv_positions,
            warmup_iters: args.warmup,
            iters: args.iters,
            include_embed,
            include_lm_head,
            sync_profile: !args.no_profile,
            save_acts_path: args.save_acts,
            ref_acts_path: args.ref_acts,
            act_prompt_tokens: None,
        }),
    };

    let rt = tokio::runtime::Handle::current();
    let target = Target::Native(&nat);
    let run = tokio::task::block_in_place(|| rt.block_on(run_pipeline(&target, &cfg)))?;
    let _ = engine.shutdown_workers();

    if let Some(ref out_path) = args.output {
        save_json(out_path, &run)?;
        println!("wrote benchmark artifact: {}", out_path.display());
    }
    let md = render_run_markdown(&run);
    if let Some(ref md_path) = args.markdown {
        write_markdown(md_path, &md)?;
        println!("wrote markdown report   : {}", md_path.display());
    }
    println!("{md}");
    Ok(())
}

pub(crate) fn cmd_snapshot_acts(
    dev: Device,
    args: SnapshotActsArgs,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    args.ssd.apply_to(&mut stack.ssd)?;
    let kv_dtype: KvDType = parse_kv_dtype(&args.kv_dtype)?;
    let dist_cfg = args.dist.to_config()?;
    let eff_max_batch = args.max_batch.unwrap_or(stack.engine.max_batch).max(1);
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let label = args.label.unwrap_or_else(|| {
        args.model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("baseline")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist_scoped(
        dev,
        &args.model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: !args.no_repack,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: args.ctx,
            kv_dtype,
            max_batch: eff_max_batch,
            npu_offload: stack.npu,
            memory_tiers: stack.memory,
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            loras: Vec::new(),
            ..EngineConfig::default()
        },
        &dist_cfg,
        args.load_layers,
    )?);
    if crate::run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let nat = NativeEngineTarget::new(
        engine.clone(),
        label,
        args.model,
        !args.no_repack,
        format!("{:?}", dist_cfg.mode),
        dist_cfg.world_size,
        Some(dist_cfg.transport.as_str().to_owned()),
        !args.skip_model_hash,
    )?;
    let selected_layers = layer_selection.resolve(nat.engine.loaded_n_layers())?;
    let explicit_tokens = args.prompt.as_deref().map(|p| nat.encode(p));
    let prompt_tokens = resolve_act_prompt_tokens(&nat, explicit_tokens.as_deref());
    let header = snapshot_layer_activations(&nat, &prompt_tokens, &selected_layers, &args.output)?;
    let _ = engine.shutdown_workers();
    println!(
        "wrote {} ({} layer records, hidden_dim={}, tokens={})",
        args.output.display(),
        header.records.len(),
        header.hidden_dim,
        header.prompt_tokens.len()
    );
    Ok(())
}

fn resolve_tri_flag(yes: bool, no: bool, name: &str) -> Result<Option<bool>> {
    if yes && no {
        bail!("cannot specify both --include-{name} and --no-{name}");
    }
    if yes {
        Ok(Some(true))
    } else if no {
        Ok(Some(false))
    } else {
        Ok(None)
    }
}

pub(crate) fn cmd_snapshot_logits(
    dev: Device,
    args: SnapshotLogitsArgs,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    args.ssd.apply_to(&mut stack.ssd)?;
    let kv_dtype: KvDType = parse_kv_dtype(&args.kv_dtype)?;
    let dist_cfg = args.dist.to_config()?;
    let eff_max_batch = args.max_batch.unwrap_or(stack.engine.max_batch).max(1);
    let corpus_specs = parse_corpus_specs(args.corpora.as_deref())?;
    let corpora = resolve_corpora(&corpus_specs)?;
    let storage_mode = parse_logit_mode(&args.mode, args.topk)?;

    let label = args.label.unwrap_or_else(|| {
        args.model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("baseline")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist(
        dev,
        &args.model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: !args.no_repack,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: args.ctx,
            kv_dtype,
            max_batch: eff_max_batch,
            npu_offload: stack.npu,
            memory_tiers: stack.memory,
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            loras: Vec::new(),
            engram_graft: args.engram.to_spec()?,
            ..EngineConfig::default()
        },
        &dist_cfg,
    )?);
    if crate::run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let nat = NativeEngineTarget::new(
        engine.clone(),
        label,
        args.model,
        !args.no_repack,
        format!("{:?}", dist_cfg.mode),
        dist_cfg.world_size,
        Some(dist_cfg.transport.as_str().to_owned()),
        !args.skip_model_hash,
    )?;
    let qcfg = QuantEvalConfig {
        chunks_per_domain: args.chunks,
        chunk_size: args.chunk_size,
        stride: args.stride,
        greedy_max_tokens: 32,
        storage_mode,
    };
    let header = snapshot_reference_logits(&nat, &corpora, &qcfg, &args.output)?;
    let _ = engine.shutdown_workers();
    let total_steps: usize = header.chunks.iter().map(|c| c.n_scored).sum();
    println!(
        "wrote {} ({} chunks, {} scored steps, mode={:?}, vocab={})",
        args.output.display(),
        header.chunks.len(),
        total_steps,
        header.mode,
        header.vocab_size
    );
    Ok(())
}

pub(crate) fn cmd_compare(args: CompareArgs) -> Result<()> {
    let baseline: BenchmarkRun = load_json(&args.baseline)?;
    let candidate: BenchmarkRun = load_json(&args.candidate)?;
    let policy = if let Some(ref policy_path) = args.gate_policy {
        load_json::<GatePolicy>(policy_path)?
    } else {
        GatePolicy::from_preset(GatePreset::parse(&args.preset)?)
    };
    let report = compare_runs(
        &baseline,
        &candidate,
        &policy,
        &ProvenanceCheckOptions {
            allow_kv_change: args.allow_kv_change,
            allow_engine_change: args.allow_engine_change,
            allow_backend_change: args.allow_backend_change,
        },
    );
    if let Some(ref out_path) = args.output {
        save_json(out_path, &report)?;
    }
    let md = render_comparison_markdown(&report);
    if let Some(ref md_path) = args.markdown {
        write_markdown(md_path, &md)?;
    }
    println!("{md}");
    if !report.passed {
        std::process::exit(2);
    }
    Ok(())
}

pub(crate) fn cmd_frontier(args: FrontierArgs) -> Result<()> {
    let mut runs = Vec::with_capacity(args.runs.len());
    for p in &args.runs {
        runs.push(load_json::<BenchmarkRun>(p)?);
    }
    let frontier = compute_memory_matched_pareto_frontier(&runs, args.include_kv);
    if let Some(ref out_path) = args.output {
        save_json(out_path, &frontier)?;
    }
    let md = render_frontier_markdown(&frontier);
    if let Some(ref md_path) = args.markdown {
        write_markdown(md_path, &md)?;
    }
    println!("{md}");
    Ok(())
}

pub(crate) fn cmd_ingest(args: IngestArgs) -> Result<()> {
    let mut run: BenchmarkRun = load_json(&args.run)?;
    let mut added = 0usize;
    if let Some(ref p) = args.lm_eval {
        run.external.push(ingest_lm_eval(p)?);
        added += 1;
    }
    if let Some(ref p) = args.evalplus {
        run.external.push(ingest_evalplus(p)?);
        added += 1;
    }
    if let Some(ref p) = args.livecodebench {
        run.external.push(ingest_livecodebench(p)?);
        added += 1;
    }
    if added == 0 {
        bail!("specify at least one external artifact (--lm-eval, --evalplus, --livecodebench)");
    }
    let out_path = args.output.unwrap_or(args.run);
    save_json(&out_path, &run)?;
    println!(
        "updated {} with {added} external harness result(s)",
        out_path.display()
    );
    Ok(())
}

fn parse_usize_list(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| {
            p.parse::<usize>()
                .with_context(|| format!("invalid integer '{p}'"))
        })
        .collect()
}

fn parse_corpus_specs(s: Option<&str>) -> Result<Vec<(String, PathBuf)>> {
    let Some(raw) = s else {
        return Ok(Vec::new());
    };
    let mut specs = Vec::new();
    for entry in raw.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let Some((dom, path)) = entry.split_once('=') else {
            bail!("invalid --corpora entry '{entry}' (expected domain=path)");
        };
        specs.push((dom.trim().to_owned(), PathBuf::from(path.trim())));
    }
    Ok(specs)
}

fn parse_logit_mode(mode: &str, topk: u16) -> Result<LogitStorageMode> {
    match mode.to_ascii_lowercase().as_str() {
        "topk" | "top-k" => Ok(LogitStorageMode::TopKTail { k: topk.max(1) }),
        "full" | "full-f16" | "f16" => Ok(LogitStorageMode::FullF16),
        other => bail!("unknown logits-mode '{other}' (expected topk or full-f16)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use dubu_core::SsdOffloadConfig;
    use dubu_core::ssd::SsdOffloadMode;

    #[derive(Parser)]
    struct TestEvalCli {
        #[command(subcommand)]
        action: EvalAction,
    }

    #[test]
    fn eval_run_parses_max_batch_and_ssd_offload_flags() {
        let cli = TestEvalCli::try_parse_from([
            "eval",
            "run",
            "-m",
            "dummy.gguf",
            "--max-batch",
            "64",
            "--ssd-offload",
            "resident",
        ])
        .expect("eval run should accept --max-batch and --ssd-offload");
        match cli.action {
            EvalAction::Run(args) => {
                assert_eq!(args.max_batch, Some(64));
                let mut ssd = SsdOffloadConfig::default();
                args.ssd.apply_to(&mut ssd).expect("apply ssd args");
                assert_eq!(ssd.mode, SsdOffloadMode::Resident);
            }
            _ => panic!("expected EvalAction::Run"),
        }
    }
}
