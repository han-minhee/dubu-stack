use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use dubu_bench::bench::behavioral::RulerConfig;
use dubu_bench::bench::corpora::{default_greedy_prompts, resolve_corpora};
use dubu_bench::bench::external::{ingest_evalplus, ingest_livecodebench, ingest_lm_eval};
use dubu_bench::bench::gate::{GatePolicy, GatePreset, ProvenanceCheckOptions, compare_runs};
use dubu_bench::bench::layer_bench::{
    EvalScope, LayerBenchConfig, LayerSelection, resolve_act_prompt_tokens,
    snapshot_layer_activations,
};
use dubu_bench::bench::logits::LogitStorageMode;
use dubu_bench::bench::pareto::compute_memory_matched_pareto_frontier;
use dubu_bench::bench::perf::PerfConfig;
use dubu_bench::bench::quant_metrics::{QuantEvalConfig, snapshot_reference_logits};
use dubu_bench::bench::report::{
    load_json, render_comparison_markdown, render_frontier_markdown, render_run_markdown,
    save_json, write_markdown,
};
use dubu_bench::bench::schema::{BenchmarkRun, SloConfig};
use dubu_bench::bench::target::{HttpEndpointKind, HttpOpenAiTarget, NativeEngineTarget, Target};
use dubu_bench::bench::{PipelineConfig, PipelineTiers, run_pipeline};
use dubu_dist::dist::DistConfig;
use dubu_engine::engine::{Engine, EngineConfig};
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_models::models::LoadOptions;

use crate::cmd::{info as info_cmd, setup as setup_cmd};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum BenchPresetArg {
    Quick,
    Perf,
    Quant,
    Full,
}

#[derive(Args)]
pub struct EvalRunArgs {
    /// Local GGUF, .dubu, or installed model ID (defaults to `runtime.default_model`)
    pub model: Option<PathBuf>,
    /// Preset sweep profile: quick (default probe), perf, quant, or full 4-tier pipeline
    #[arg(long, value_enum, default_value_t = BenchPresetArg::Quick)]
    pub preset: BenchPresetArg,
    /// Optional explicit comma-separated tiers override: all, or subset of perf,quant,behavioral,layers
    #[arg(long)]
    pub tiers: Option<String>,
    /// Human-readable label for this candidate run
    #[arg(long)]
    pub label: Option<String>,
    /// Output path for BenchmarkRun JSON artifact
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    /// Optional Markdown summary output path
    #[arg(long)]
    pub markdown: Option<PathBuf>,
    /// Context length capacity override (defaults to resolved dubu.toml)
    #[arg(long)]
    pub ctx: Option<usize>,
    /// KV cache dtype override (f16, q8, q4, k4v3, k4v2)
    #[arg(long)]
    pub kv_dtype: Option<String>,
    /// Execution recipe override (auto, universal, built-in hardware/workload recipe, or custom; see `dubu config recipes`)
    #[arg(long)]
    pub recipe: Option<String>,
    /// Max batch capacity override (defaults to resolved dubu.toml)
    #[arg(long)]
    pub max_batch: Option<usize>,
    /// Skip SHA-256 hashing of large local model files
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,

    // --- HTTP Target ---
    /// HTTP OpenAI/llama.cpp server base URL (e.g. http://127.0.0.1:13828)
    #[arg(long, help_heading = "HTTP Target")]
    pub endpoint: Option<String>,
    /// Model ID sent to HTTP endpoint
    #[arg(long, default_value = "default", help_heading = "HTTP Target")]
    pub model_id: String,
    /// Optional Bearer API key for HTTP endpoint
    #[arg(long, help_heading = "HTTP Target")]
    pub api_key: Option<String>,
    /// HTTP endpoint protocol: openai or llama-cpp
    #[arg(long, default_value = "openai", help_heading = "HTTP Target")]
    pub endpoint_kind: String,

    // --- Performance ---
    /// Enable detailed per-operator profiling when `--preset quick`
    #[arg(long, default_value_t = false, help_heading = "Performance")]
    pub profile: bool,
    /// Decode batch size when `--preset quick`
    #[arg(long, default_value_t = 1, help_heading = "Performance")]
    pub batch_decode: usize,
    /// Prompt length override when `--preset quick`
    #[arg(long, help_heading = "Performance")]
    pub prompt_len: Option<usize>,
    /// Generated token length override when `--preset quick`
    #[arg(long, help_heading = "Performance")]
    pub gen_len: Option<usize>,
    /// Comma-separated prompt lengths for Tier-1 perf sweep
    #[arg(long, default_value = "512,2048,8192", help_heading = "Performance")]
    pub ctx_sweep: String,
    /// Decode tokens per performance request
    #[arg(long, default_value_t = 64, help_heading = "Performance")]
    pub decode_tokens: usize,
    /// Comma-separated concurrency levels (HTTP targets)
    #[arg(long, default_value = "1", help_heading = "Performance")]
    pub concurrency: String,
    /// Repeats per performance cell
    #[arg(long, default_value_t = 2, help_heading = "Performance")]
    pub repeats: usize,
    /// SLO threshold for TTFT (ms)
    #[arg(long, default_value_t = 500.0, help_heading = "Performance")]
    pub slo_ttft_ms: f64,
    /// SLO threshold for ITL P95 (ms)
    #[arg(long, default_value_t = 50.0, help_heading = "Performance")]
    pub slo_itl_p95_ms: f64,
    /// SLO threshold for TPOT (ms)
    #[arg(long, default_value_t = 40.0, help_heading = "Performance")]
    pub slo_tpot_ms: f64,

    // --- Layers ---
    /// Execution scope: full, partial, or layer
    #[arg(long, default_value = "full", help_heading = "Layers")]
    pub scope: String,
    /// Layer selection when scoping/profiling: all, 5, 0,1,15, or 0..4 / 0..=3
    #[arg(long, default_value = "all", help_heading = "Layers")]
    pub layers: String,
    /// Fast partial weight loading: only load first K layers from GGUF/.dubu
    #[arg(long, help_heading = "Layers")]
    pub load_layers: Option<usize>,
    /// Collect per-operator GPU timing breakdown on selected layers
    #[arg(long, default_value_t = false, help_heading = "Layers")]
    pub profile_layers: bool,
    /// Comma-separated KV positions for scoped layer/partial timing
    #[arg(long, default_value = "0,512,2048", help_heading = "Layers")]
    pub kv_positions: String,
    /// Comma-separated batch sizes for scoped layer/partial timing
    #[arg(long, default_value = "1", help_heading = "Layers")]
    pub batch_sizes: String,
    /// Timed iterations per scoped layer/partial cell
    #[arg(long, default_value_t = 20, help_heading = "Layers")]
    pub layer_iters: usize,
    #[arg(long, default_value_t = false, help_heading = "Layers")]
    pub include_embed: bool,
    #[arg(long, default_value_t = false, help_heading = "Layers")]
    pub no_embed: bool,
    #[arg(long, default_value_t = false, help_heading = "Layers")]
    pub include_head: bool,
    #[arg(long, default_value_t = false, help_heading = "Layers")]
    pub no_head: bool,
    /// Save per-layer hidden activations (.dubu-act) while running
    #[arg(long, help_heading = "Layers")]
    pub save_acts: Option<PathBuf>,
    /// Reference .dubu-act snapshot for per-layer cosine/Rel-L2/SQNR drift scoring
    #[arg(long, help_heading = "Layers")]
    pub ref_acts: Option<PathBuf>,

    // --- Quantization & Logits ---
    /// Comma-separated domain=path corpora specs (defaults to built-in multi-domain corpora)
    #[arg(long, help_heading = "Quantization & Logits")]
    pub corpora: Option<String>,
    #[arg(long, default_value_t = 4, help_heading = "Quantization & Logits")]
    pub chunks: usize,
    #[arg(long, default_value_t = 512, help_heading = "Quantization & Logits")]
    pub chunk_size: usize,
    #[arg(long, default_value_t = 256, help_heading = "Quantization & Logits")]
    pub stride: usize,
    /// Reference .dubu-log snapshot for exact KLD / JSD / Top-1 flip scoring
    #[arg(long, help_heading = "Quantization & Logits")]
    pub ref_logits: Option<PathBuf>,
    /// Optionally save this run's .dubu-log snapshot while evaluating
    #[arg(long, help_heading = "Quantization & Logits")]
    pub save_logits: Option<PathBuf>,
    /// Storage mode for --save-logits: topk or full-f16
    #[arg(long, default_value = "topk", help_heading = "Quantization & Logits")]
    pub logits_mode: String,
    #[arg(long, default_value_t = 64, help_heading = "Quantization & Logits")]
    pub logits_topk: u16,
    #[arg(long, default_value_t = 32, help_heading = "Quantization & Logits")]
    pub greedy_tokens: usize,
    #[arg(long, help_heading = "Quantization & Logits")]
    pub ingest_lm_eval: Option<PathBuf>,
    #[arg(long, help_heading = "Quantization & Logits")]
    pub ingest_evalplus: Option<PathBuf>,
    #[arg(long, help_heading = "Quantization & Logits")]
    pub ingest_livecodebench: Option<PathBuf>,

    // --- RULER ---
    #[arg(long, default_value = "512,2048,8192", help_heading = "RULER")]
    pub ruler_lengths: String,
    #[arg(long, default_value = "10,50,90", help_heading = "RULER")]
    pub ruler_depths: String,
    #[arg(long, default_value_t = 2026, help_heading = "RULER")]
    pub ruler_seed: u64,
    #[arg(long, default_value_t = false, help_heading = "RULER")]
    pub skip_ruler: bool,
}

impl EvalRunArgs {
    pub(crate) fn quick_for_model(model: PathBuf) -> Self {
        Self {
            model: Some(model),
            preset: BenchPresetArg::Quick,
            tiers: None,
            label: None,
            output: None,
            markdown: None,
            ctx: None,
            kv_dtype: None,
            recipe: None,
            max_batch: None,
            skip_model_hash: true,
            endpoint: None,
            model_id: "default".to_owned(),
            api_key: None,
            endpoint_kind: "openai".to_owned(),
            profile: false,
            batch_decode: 1,
            prompt_len: None,
            gen_len: None,
            ctx_sweep: "512,2048,8192".to_owned(),
            decode_tokens: 64,
            concurrency: "1".to_owned(),
            repeats: 2,
            slo_ttft_ms: 500.0,
            slo_itl_p95_ms: 50.0,
            slo_tpot_ms: 40.0,
            scope: "full".to_owned(),
            layers: "all".to_owned(),
            load_layers: None,
            profile_layers: false,
            kv_positions: "0,512,2048".to_owned(),
            batch_sizes: "1".to_owned(),
            layer_iters: 20,
            include_embed: false,
            no_embed: false,
            include_head: false,
            no_head: false,
            save_acts: None,
            ref_acts: None,
            corpora: None,
            chunks: 4,
            chunk_size: 512,
            stride: 256,
            ref_logits: None,
            save_logits: None,
            logits_mode: "topk".to_owned(),
            logits_topk: 64,
            greedy_tokens: 32,
            ingest_lm_eval: None,
            ingest_evalplus: None,
            ingest_livecodebench: None,
            ruler_lengths: "512,2048,8192".to_owned(),
            ruler_depths: "10,50,90".to_owned(),
            ruler_seed: 2026,
            skip_ruler: false,
        }
    }
}

#[derive(Args)]
pub struct EvalLayersArgs {
    /// Local GGUF, .dubu, or installed model ID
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
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 20)]
    pub iters: usize,
    #[arg(long, default_value_t = false)]
    pub no_profile: bool,
    #[arg(long, default_value_t = false)]
    pub include_embed: bool,
    #[arg(long, default_value_t = false)]
    pub no_embed: bool,
    #[arg(long, default_value_t = false)]
    pub include_head: bool,
    #[arg(long, default_value_t = false)]
    pub no_head: bool,
    #[arg(long)]
    pub save_acts: Option<PathBuf>,
    #[arg(long)]
    pub ref_acts: Option<PathBuf>,
    #[arg(long)]
    pub ctx: Option<usize>,
    #[arg(long)]
    pub kv_dtype: Option<String>,
    #[arg(long)]
    pub max_batch: Option<usize>,
    #[arg(long, default_value_t = false)]
    pub skip_model_hash: bool,
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub markdown: Option<PathBuf>,
}

pub struct SnapshotCmdArgs {
    pub model: PathBuf,
    pub label: Option<String>,
    pub layers: String,
    pub load_layers: Option<usize>,
    pub prompt: Option<String>,
    pub ctx: Option<usize>,
    pub kv_dtype: Option<String>,
    pub corpora: Option<String>,
    pub chunks: usize,
    pub chunk_size: usize,
    pub stride: usize,
    pub mode: String,
    pub topk: u16,
    pub skip_model_hash: bool,
    pub output: PathBuf,
}

#[derive(Args)]
pub struct CompareArgs {
    /// Baseline BenchmarkRun JSON artifact
    pub baseline: PathBuf,
    /// Candidate BenchmarkRun JSON artifact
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

fn resolve_default_model_path(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(m) = explicit {
        return Ok(setup_cmd::resolve_model_input(&m));
    }
    let paths = dubu_catalog::catalog::Paths::resolve();
    let saved = dubu_core::core::DubuConfig::load_toml_patch(&paths.config_path).ok();
    let reg = dubu_catalog::catalog::ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    saved
        .and_then(|s| s.runtime?.default_model)
        .and_then(|id| reg.resolve_path(&id))
        .or_else(|| reg.models.values().next().map(|m| m.primary_path.clone()))
        .context("no model specified and no model installed; pass <MODEL> or run `dubu pull`")
}

pub(crate) fn cmd_run_eval(
    args: EvalRunArgs,
    backend_arg: &str,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let is_quick = args.preset == BenchPresetArg::Quick
        && args.tiers.is_none()
        && args.endpoint.is_none()
        && args.ref_logits.is_none()
        && args.save_logits.is_none();

    if is_quick {
        let model_path = resolve_default_model_path(args.model)?;
        let pref = BackendPreference::parse(backend_arg)?;
        let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
        let (mut stack, _, _) =
            crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
        if let Some(c) = args.ctx {
            stack.engine.ctx = c;
        }
        if let Some(b) = args.max_batch {
            stack.engine.max_batch = b;
        }
        if let Some(ref r) = args.recipe {
            stack.engine.recipe = r.clone();
        }
        stack.validate()?;
        let kv_dtype = info_cmd::resolve_kv_dtype(
            args.kv_dtype.as_deref(),
            &stack.engine.kv_dtype,
            dev.profile.prefer_q8_kv,
        )?;
        let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
        let speculative = stack.engine.speculative.clone();
        return dubu_bench::bench::micro::run_model_bench(
            dev,
            &dubu_bench::bench::micro::ModelBenchRequest {
                model_path,
                repack_soa: stack.engine.repack_soa,
                profile: args.profile,
                kv_dtype,
                batch_decode: args.batch_decode,
                prompt_len: args.prompt_len,
                gen_len: args.gen_len,
                speculative,
                dist_cfg,
                loras: Vec::new(),
            },
            &stack,
        );
    }

    if args.model.is_some() && args.endpoint.is_some() {
        bail!("specify either <MODEL> or --endpoint <http://...>, not both");
    }
    if args.endpoint.is_none() && args.model.is_none() {
        // Fall through to default model resolution for native target.
    }
    if args.endpoint.is_some() && args.load_layers.is_some() {
        bail!("--load-layers is only supported for native GGUF/.dubu models");
    }

    let scope = EvalScope::parse(&args.scope)?;
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let include_embed = resolve_tri_flag(args.include_embed, args.no_embed, "embed")?;
    let include_lm_head = resolve_tri_flag(args.include_head, args.no_head, "head")?;
    let kv_positions = parse_usize_list(&args.kv_positions)?;
    let batch_sizes = parse_usize_list(&args.batch_sizes)?;

    let mut tiers = if let Some(ref t) = args.tiers {
        PipelineTiers::parse(t)?
    } else {
        match args.preset {
            BenchPresetArg::Quick | BenchPresetArg::Perf => PipelineTiers {
                perf: true,
                quant: false,
                behavioral: false,
                layers: false,
            },
            BenchPresetArg::Quant => PipelineTiers {
                perf: false,
                quant: true,
                behavioral: false,
                layers: false,
            },
            BenchPresetArg::Full => PipelineTiers {
                perf: true,
                quant: true,
                behavioral: true,
                layers: true,
            },
        }
    };
    let has_layer_flags = args.profile_layers
        || args.save_acts.is_some()
        || args.ref_acts.is_some()
        || args.load_layers.is_some()
        || !matches!(layer_selection, LayerSelection::All);
    if args.preset == BenchPresetArg::Full
        && args.tiers.is_none()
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
    let run = if let Some(endpoint) = args.endpoint {
        let kind = HttpEndpointKind::parse(&args.endpoint_kind)?;
        let label = args.label.unwrap_or_else(|| args.model_id.clone());
        let http = HttpOpenAiTarget::new(
            endpoint,
            args.model_id,
            label,
            args.api_key,
            kind,
            args.ctx.unwrap_or(4096),
            args.kv_dtype,
        )?;
        let target = Target::Http(&http);
        tokio::task::block_in_place(|| rt.block_on(run_pipeline(&target, &cfg)))?
    } else {
        let model_path = resolve_default_model_path(args.model)?;
        let pref = BackendPreference::parse(backend_arg)?;
        let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
        let (mut stack, _, _npu) =
            crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
        if let Some(c) = args.ctx {
            stack.engine.ctx = c;
        }
        if let Some(b) = args.max_batch {
            stack.engine.max_batch = b;
        }
        if let Some(ref r) = args.recipe {
            stack.engine.recipe = r.clone();
        }
        stack.validate()?;
        let kv_dtype = info_cmd::resolve_kv_dtype(
            args.kv_dtype.as_deref(),
            &stack.engine.kv_dtype,
            dev.profile.prefer_q8_kv,
        )?;
        let dist_cfg: DistConfig = info_cmd::dist_config_from_cluster(&stack.cluster)?;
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
                    repack_soa: stack.engine.repack_soa,
                    ssd_offload: stack.ssd.clone(),
                    ..LoadOptions::default()
                },
                max_context_len: stack.engine.ctx,
                kv_dtype,
                kv_dtype_explicit: args.kv_dtype.is_some(),
                max_batch: stack.engine.max_batch,
                moe_spec_expert_budget: stack.engine.speculative.expert_budget,
                npu_offload: stack.npu.clone(),
                memory_tiers: stack.memory.clone(),
                reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                loras: Vec::new(),
                recipe: stack.engine.recipe.clone(),
                custom_recipes: stack.recipes.clone(),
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
            stack.engine.repack_soa,
            format!("{:?}", dist_cfg.mode),
            dist_cfg.world_size,
            Some(dist_cfg.transport.as_str().to_owned()),
            !args.skip_model_hash,
        )?
        .with_speculative(stack.engine.speculative.clone());
        let target = Target::Native(&nat);
        let res = tokio::task::block_in_place(|| rt.block_on(run_pipeline(&target, &cfg)))?;
        let _ = engine.shutdown_workers();
        res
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
    let model_path = setup_cmd::resolve_model_input(&args.model);
    let scope = EvalScope::parse(&args.scope)?;
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let include_embed = resolve_tri_flag(args.include_embed, args.no_embed, "embed")?;
    let include_lm_head = resolve_tri_flag(args.include_head, args.no_head, "head")?;
    let kv_positions = parse_usize_list(&args.kv_positions)?;
    let batch_sizes = parse_usize_list(&args.batch_sizes)?;

    let pref = BackendPreference::parse(backend_arg)?;
    let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    if let Some(c) = args.ctx {
        stack.engine.ctx = c;
    }
    if let Some(b) = args.max_batch {
        stack.engine.max_batch = b;
    }
    stack.validate()?;
    let kv_dtype = info_cmd::resolve_kv_dtype(
        args.kv_dtype.as_deref(),
        &stack.engine.kv_dtype,
        dev.profile.prefer_q8_kv,
    )?;
    let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
    let label = args.label.unwrap_or_else(|| {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("uma-layers")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist_scoped(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: stack.engine.repack_soa,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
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
        model_path,
        stack.engine.repack_soa,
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
    args: SnapshotCmdArgs,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let model_path = setup_cmd::resolve_model_input(&args.model);
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    if let Some(c) = args.ctx {
        stack.engine.ctx = c;
    }
    stack.validate()?;
    let kv_dtype = info_cmd::resolve_kv_dtype(
        args.kv_dtype.as_deref(),
        &stack.engine.kv_dtype,
        dev.profile.prefer_q8_kv,
    )?;
    let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
    let layer_selection = LayerSelection::parse(&args.layers)?;
    let label = args.label.unwrap_or_else(|| {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("baseline")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist_scoped(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: stack.engine.repack_soa,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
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
        model_path,
        stack.engine.repack_soa,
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
    args: SnapshotCmdArgs,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
) -> Result<()> {
    let model_path = setup_cmd::resolve_model_input(&args.model);
    let (mut stack, _, _npu) =
        crate::resolve_stack_config(&dev, config_path, sets, backend_override)?;
    if let Some(c) = args.ctx {
        stack.engine.ctx = c;
    }
    stack.validate()?;
    let kv_dtype = info_cmd::resolve_kv_dtype(
        args.kv_dtype.as_deref(),
        &stack.engine.kv_dtype,
        dev.profile.prefer_q8_kv,
    )?;
    let dist_cfg = info_cmd::dist_config_from_cluster(&stack.cluster)?;
    let corpus_specs = parse_corpus_specs(args.corpora.as_deref())?;
    let corpora = resolve_corpora(&corpus_specs)?;
    let storage_mode = parse_logit_mode(&args.mode, args.topk)?;

    let label = args.label.unwrap_or_else(|| {
        model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("baseline")
            .to_owned()
    });
    let engine = Arc::new(Engine::load_dist(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: stack.engine.repack_soa,
                ssd_offload: stack.ssd,
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
            npu_offload: stack.npu,
            memory_tiers: stack.memory,
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            loras: Vec::new(),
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
        model_path,
        stack.engine.repack_soa,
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
