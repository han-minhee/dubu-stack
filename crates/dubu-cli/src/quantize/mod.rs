use anyhow::{Context, Result, bail};
use dubu_core::{DubuShardWriter, UmaMemoryBudget, WorkloadClass};
use dubu_gguf::{GgufFile, ImatrixFile};
use dubu_models::{ModelArch, ModelConfig};
use dubu_tokenizer::Tokenizer;
use rayon::prelude::*;
use std::path::PathBuf;

mod recipe;
#[cfg(test)]
mod tests;
#[allow(unused_imports)]
use recipe::*;
mod budget;
#[allow(unused_imports)]
use budget::*;
mod safetensors;
#[allow(unused_imports)]
use safetensors::*;
mod encode;
#[allow(unused_imports)]
use encode::*;
mod hf;
#[allow(unused_imports)]
use hf::*;
mod gguf;
#[allow(unused_imports)]
use gguf::*;

pub use budget::build_model_budget_plan;
pub use recipe::QuantRecipe;
pub use recipe::ResolvedRecipe;

pub struct QuantizeArgs {
    pub input: PathBuf,
    pub imatrix: Option<PathBuf>,
    pub tp: usize,
    pub recipe: String,
    pub output_dir: PathBuf,
    pub threads: usize,
    pub analyze: bool,
    pub budget_gb: Option<f64>,
    pub workload: String,
    pub ctx: Option<usize>,
    pub batch: usize,
    pub d_over_n: Option<f64>,
    pub block_ldlq: bool,
    pub e2e_qp: bool,
}

pub fn run_quantize(args: QuantizeArgs) -> Result<()> {
    let _ldlq_guard = BlockLdlqGuard::enter(args.block_ldlq);
    let _e2e_qp_guard = E2eQpGuard::enter(args.e2e_qp || args.block_ldlq);
    if args.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global();
    }
    if args.tp == 0 {
        bail!("--tp must be >= 1");
    }
    let recipe = QuantRecipe::parse(&args.recipe)?;
    let is_hf_dir =
        args.input.is_dir() && args.input.join("model.safetensors.index.json").is_file();

    let (config, tokenizer_opt) = if is_hf_dir {
        let cfg = ModelConfig::from_hf_dir(&args.input)
            .context("failed to parse HF config.json from --input")?;
        let tok = Tokenizer::from_hf_dir(&args.input).ok();
        (cfg, tok)
    } else {
        let gguf = GgufFile::open(&args.input)
            .with_context(|| format!("failed to open GGUF input {}", args.input.display()))?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf.metadata).ok();
        (cfg, tok)
    };

    let imatrix = if let Some(im_path) = &args.imatrix {
        tracing::info!("loading imatrix from {}", im_path.display());
        Some(ImatrixFile::load(im_path).context("failed to load imatrix GGUF")?)
    } else {
        None
    };

    let use_budget_planner = recipe == QuantRecipe::Budget
        || (recipe == QuantRecipe::Ladder && args.budget_gb.is_some());
    let resolved = if use_budget_planner {
        let workload = WorkloadClass::parse(&args.workload)?;
        let budget_gb = args.budget_gb.unwrap_or_else(|| {
            UmaMemoryBudget::for_system_uma(UmaMemoryBudget::detect_system_ram())
                .allocatable_bytes() as f64
                / (1024.0 * 1024.0 * 1024.0)
        });
        let ctx = args
            .ctx
            .unwrap_or_else(|| config.max_context_len.clamp(4096, 32_768));
        let plan = build_model_budget_plan(
            &config,
            args.tp,
            budget_gb,
            workload,
            ctx,
            args.batch.max(1),
            args.d_over_n,
            imatrix.as_ref(),
        )?;
        print_budget_analysis(&plan, args.tp);
        ResolvedRecipe::Planned {
            plan: Box::new(plan),
        }
    } else {
        print_analysis(&config, args.tp, recipe);
        ResolvedRecipe::Static(recipe)
    };

    if args.analyze {
        return Ok(());
    }

    std::fs::create_dir_all(&args.output_dir).with_context(|| {
        format!(
            "failed to create output directory {}",
            args.output_dir.display()
        )
    })?;

    let metadata_json = serde_json::json!({
        "config": config,
        "tokenizer": tokenizer_opt.as_ref().map(|t| t.to_serializable()),
    });

    let mut writers = Vec::with_capacity(args.tp);
    for rank in 0..args.tp {
        let out_path = args
            .output_dir
            .join(dubu_core::dubu_weight_filename(rank, args.tp));
        let w = DubuShardWriter::create(
            &out_path,
            config.arch.prefix(),
            rank,
            args.tp,
            "tp",
            resolved.name(),
            metadata_json.clone(),
        )
        .with_context(|| format!("failed to create {}", out_path.display()))?;
        writers.push(w);
    }

    if is_hf_dir {
        let mut st = SafeTensorsSource::open(&args.input)?;
        if config.arch == ModelArch::DeepSeekV41 {
            quantize_hf_deepseek41(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                &mut writers,
                &args.output_dir,
                &metadata_json,
            )?;
        } else {
            quantize_hf_model(&mut st, &config, &resolved, imatrix.as_ref(), &mut writers)?;
        }
    } else {
        let gguf = GgufFile::open(&args.input)?;
        quantize_gguf_model(&gguf, &config, &resolved, imatrix.as_ref(), &mut writers)?;
    }

    for (rank, w) in writers.into_iter().enumerate() {
        let header = w.finish()?;
        let payload_bytes: u64 = header.tensors.iter().map(|t| t.total_bytes()).sum();
        let out_path = args
            .output_dir
            .join(dubu_core::dubu_weight_filename(rank, args.tp));
        let disk_bytes = std::fs::metadata(&out_path)?.len();
        println!(
            "wrote {} ({} tensors, {:.2} GiB payload, {:.2} GiB on disk)",
            out_path.display(),
            header.tensors.len(),
            payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}
