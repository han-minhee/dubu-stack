//! Budget-guided Row-Quad quantization and LoRA folding into `.dubu` shards.

use anyhow::{Context, Result, bail};
use dubu_core::core::{HessianArchive, MemoryBudget, ShardWriter, WorkloadClass};
use dubu_core::gguf::{GgufFile, ImatrixFile};
use dubu_models::models::{HostLoraPair, ModelArch, ModelConfig, load_lora_host_f32};
use dubu_tokenizer::tokenizer::Tokenizer;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

mod recipe;
#[cfg(test)]
mod tests;
use recipe::*;
mod budget;
mod budget_report;
use budget_report::*;
pub mod calibrate;
mod empirical;
pub use empirical::SensitivityProfile;
mod safetensors;
use safetensors::*;
mod encode;
use encode::*;
mod hf;
use hf::*;
mod gguf;
use gguf::*;
pub mod fp4;
mod iq3_s;
pub mod media;

pub use fp4::{
    Fp4QuantStats, Fp4ScaleMode, f32_to_e8m0_round, f32_to_ue4m3_round, fwht_block_inplace,
    measure_fp4_stats, mr_gptq_rotate_row_inplace, mr_gptq_unrotate_row_inplace,
    quantize_mxfp4_mr_gptq_row, quantize_mxfp4_row, quantize_nvfp4_row,
};

pub use budget::{
    build_model_budget_plan, build_model_budget_plan_for_recipe,
    build_model_budget_plan_with_calibration,
};
pub use calibrate::{
    Block32HessianArchive, Block32RotatedHessian, CalibrationArtifacts, CalibrationOptions,
    DEFAULT_CALIBRATE_CHUNKS, run_auto_calibration, run_auto_calibration_with_target,
};
pub use dubu_core::core::budget::TensorKldMetrics;
pub use empirical::{
    EmpiricalProfileResult, SUPER_WEIGHT_ACT_OUTLIER_THRESHOLD, SUPER_WEIGHT_PEAK_TO_RMS_THRESHOLD,
    SuperWeightStats, analyze_super_weight_stats,
};
pub use media::{
    DEFAULT_CONVROT_GROUP_SIZE, FP8_E4M3FN_MAX, MediaQuantConfig, MediaQuantFormat, MediaQuantPlan,
    MediaQuantReport, MediaTensorStat, analyze_media_safetensors, quantize_media_safetensors,
    resolve_media_output_path,
};
pub use recipe::QuantRecipe;
pub use recipe::ResolvedRecipe;

/// Optional native auto-calibration settings (`--auto-calibrate`, `--calibrate-out`,
/// `--calibrate-chunks`, `--calibration-corpus`).
#[derive(Debug, Clone, Default)]
pub struct AutoCalibrateConfig {
    pub enabled: bool,
    pub out_dir: Option<PathBuf>,
    pub chunks: usize,
    pub corpora: Vec<String>,
}

/// Parse repeatable `--calibration-corpus <domain=path>` entries.
pub fn parse_calibration_corpora(specs: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::with_capacity(specs.len());
    for raw in specs {
        let Some((domain, path)) = raw.split_once('=') else {
            bail!("invalid --calibration-corpus '{raw}' (expected <domain>=<path>)");
        };
        let domain = domain.trim();
        let path = path.trim();
        if domain.is_empty() || path.is_empty() {
            bail!("invalid --calibration-corpus '{raw}' (domain and path must be non-empty)");
        }
        out.push((domain.to_owned(), PathBuf::from(path)));
    }
    Ok(out)
}

pub struct QuantizeOptions {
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
    pub gsq: bool,
    pub empirical: bool,
    pub hessians: Option<PathBuf>,
    pub sensitivity: Option<PathBuf>,
    pub lora: Option<PathBuf>,
}

pub fn fold_lora_2d_inplace(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    pair: &HostLoraPair,
) -> Result<()> {
    if rows != pair.out_dim || cols != pair.in_dim {
        bail!(
            "LoRA shape mismatch for {}: weight=({rows},{cols}) vs lora=({},{})",
            pair.target,
            pair.out_dim,
            pair.in_dim
        );
    }
    let scale = pair.base_scale();
    let r = pair.r;
    if r == 0 || scale == 0.0 {
        return Ok(());
    }
    mat.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        let b_row = &pair.b_f32[i * r..(i + 1) * r];
        for (j, cell) in row.iter_mut().enumerate() {
            let mut delta = 0.0f32;
            for k in 0..r {
                delta += b_row[k] * pair.a_f32[k * cols + j];
            }
            *cell += scale * delta;
        }
    });
    Ok(())
}

pub fn maybe_fold_lora_2d(
    name: &str,
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    lora: Option<&BTreeMap<String, HostLoraPair>>,
    matched: &mut BTreeSet<String>,
) -> Result<()> {
    if let Some(pair) = lora.and_then(|m| m.get(name)) {
        fold_lora_2d_inplace(mat, rows, cols, pair)?;
        matched.insert(name.to_owned());
    }
    Ok(())
}

pub fn run_quantize(args: QuantizeOptions) -> Result<()> {
    run_quantize_with_calibration(args, None)
}

pub fn run_quantize_with_calibration(
    mut args: QuantizeOptions,
    auto_cal: Option<AutoCalibrateConfig>,
) -> Result<()> {
    let recipe = QuantRecipe::parse(&args.recipe)?;
    let is_dynamic_hq = recipe == QuantRecipe::DynamicHq;
    let _dynamic_hq_guard = DynamicHqGuard::enter(is_dynamic_hq);
    let _ldlq_guard = BlockLdlqGuard::enter(args.block_ldlq || is_dynamic_hq);
    let _e2e_qp_guard = E2eQpGuard::enter(args.e2e_qp || args.block_ldlq || is_dynamic_hq);
    let _gsq_guard = GsqGuard::enter(args.gsq);
    if args.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global();
    }
    if args.tp == 0 {
        bail!("--tp must be >= 1");
    }
    if recipe.is_media_speed() {
        let format = match recipe {
            QuantRecipe::MediaSpeedFp8 => MediaQuantFormat::Fp8E4M3Scaled,
            _ => MediaQuantFormat::W8A8Int8ConvRot {
                group_size: DEFAULT_CONVROT_GROUP_SIZE,
            },
        };
        let cfg = MediaQuantConfig {
            format,
            ..MediaQuantConfig::default()
        };
        if args.analyze {
            let plan = analyze_media_safetensors(&args.input, &cfg)?;
            println!("{}", serde_json::to_string_pretty(&plan)?);
            return Ok(());
        }
        let out_path = resolve_media_output_path(&args.input, &args.output_dir, format);
        let report = quantize_media_safetensors(&args.input, &out_path, &cfg)?;
        println!(
            "wrote {} ({} quantized, {} preserved, {:.2} GiB -> {:.2} GiB, PSNR={:.2} dB, SQNR={:.2} dB, sha256={})",
            report.output_path,
            report.quantized_tensors,
            report.preserved_tensors,
            report.input_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            report.output_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            report.aggregate_psnr_db,
            report.aggregate_sqnr_db,
            report.output_sha256,
        );
        return Ok(());
    }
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

    let workload = WorkloadClass::parse(&args.workload)?;
    let mut calibrated_sensitivity: Option<SensitivityProfile> = None;
    let mut block32_hessian_path: Option<PathBuf> = None;
    if let Some(cal_cfg) = auto_cal.as_ref().filter(|c| c.enabled) {
        let custom_corpora = parse_calibration_corpora(&cal_cfg.corpora)?;
        let out_dir = cal_cfg
            .out_dir
            .clone()
            .unwrap_or_else(|| args.output_dir.join("calibration"));
        let chunks = if cal_cfg.chunks == 0 {
            DEFAULT_CALIBRATE_CHUNKS
        } else {
            cal_cfg.chunks
        };
        let cal_opts = CalibrationOptions {
            model_path: args.input.clone(),
            out_dir,
            chunks,
            custom_corpora,
            workload,
            collect_hessians: args.hessians.is_none() && (args.block_ldlq || is_dynamic_hq),
        };
        tracing::info!(
            chunks = cal_opts.chunks,
            out_dir = %cal_opts.out_dir.display(),
            collect_hessians = cal_opts.collect_hessians,
            "running native auto-calibration"
        );
        let artifacts =
            run_auto_calibration(&cal_opts).context("native auto-calibration failed")?;
        if args.imatrix.is_none() {
            args.imatrix = artifacts.imatrix_path;
        }
        if args.hessians.is_none() {
            args.hessians = artifacts.hessian_path;
        }
        block32_hessian_path = artifacts.block32_hessian_path;
        if args.sensitivity.is_none() {
            calibrated_sensitivity = Some(artifacts.sensitivity);
        }
    }

    let imatrix = if let Some(im_path) = &args.imatrix {
        tracing::info!("loading imatrix from {}", im_path.display());
        Some(ImatrixFile::load(im_path).context("failed to load imatrix GGUF")?)
    } else {
        None
    };

    let hessians = if let Some(h_path) = &args.hessians {
        if Block32HessianArchive::has_magic(h_path) {
            block32_hessian_path = Some(h_path.clone());
            None
        } else {
            tracing::info!("loading Hessian archive from {}", h_path.display());
            Some(HessianArchive::load(h_path).context("failed to load Hessian archive")?)
        }
    } else {
        None
    };

    if block32_hessian_path.is_none() && (args.block_ldlq || is_dynamic_hq) {
        for cand_parent in [args.imatrix.as_deref(), args.sensitivity.as_deref()]
            .into_iter()
            .flatten()
            .filter_map(std::path::Path::parent)
        {
            let sib = cand_parent.join("block32_hessians.dubu-b32");
            if sib.is_file() && Block32HessianArchive::has_magic(&sib) {
                block32_hessian_path = Some(sib);
                break;
            }
        }
    }
    let block32_hessians = if let Some(b32_path) = &block32_hessian_path {
        tracing::info!(
            "loading block-32 rotated Hessian archive from {}",
            b32_path.display()
        );
        Some(std::sync::Arc::new(
            Block32HessianArchive::load(b32_path)
                .context("failed to load block-32 rotated Hessian archive")?,
        ))
    } else {
        None
    };
    let _block32_hessian_guard = Block32HessianGuard::enter(block32_hessians);

    let mut sensitivity = if let Some(s_path) = &args.sensitivity {
        tracing::info!("loading sensitivity profile from {}", s_path.display());
        Some(SensitivityProfile::load_json(s_path).context("failed to load sensitivity profile")?)
    } else {
        calibrated_sensitivity
    };

    let use_budget_planner = recipe == QuantRecipe::Budget
        || is_dynamic_hq
        || (recipe == QuantRecipe::Ladder && args.budget_gb.is_some());
    if is_dynamic_hq {
        args.empirical = true;
    }
    if args.empirical && use_budget_planner {
        tracing::info!(
            "measuring sampled-row empirical distortions and super-weights for budget planner"
        );
        let measured = if is_hf_dir {
            let mut st = SafeTensorsSource::open(&args.input)?;
            empirical::measure_hf_empirical_profile(&mut st, &config, imatrix.as_ref(), 32)?
        } else {
            let gguf = GgufFile::open(&args.input)?;
            empirical::measure_gguf_empirical_profile(&gguf, &config, imatrix.as_ref(), 32)?
        };
        if !measured.distortions.is_empty() || !measured.super_weights.is_empty() {
            let prof = sensitivity.get_or_insert_with(SensitivityProfile::default);
            prof.merge_profile_result(measured);
        }
    }
    let resolved = if use_budget_planner {
        let budget_gb = args.budget_gb.unwrap_or_else(|| {
            MemoryBudget::for_system(MemoryBudget::detect_system_ram()).allocatable_bytes() as f64
                / (1024.0 * 1024.0 * 1024.0)
        });
        let ctx = args
            .ctx
            .unwrap_or_else(|| config.max_context_len.clamp(4096, 32_768));
        let plan = build_model_budget_plan_for_recipe(
            &config,
            args.tp,
            budget_gb,
            workload,
            ctx,
            args.batch.max(1),
            args.d_over_n,
            imatrix.as_ref(),
            sensitivity.as_ref(),
            is_dynamic_hq,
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
            .join(dubu_core::core::weight_filename(rank, args.tp));
        let w = ShardWriter::create(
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

    let lora_pairs = if let Some(lora_path) = &args.lora {
        let pairs = load_lora_host_f32(lora_path)
            .with_context(|| format!("failed to load LoRA adapter {}", lora_path.display()))?;
        if pairs.is_empty() {
            bail!("no LoRA pairs found in {}", lora_path.display());
        }
        tracing::info!(
            "loaded {} LoRA pairs from {} for quantization fold-in",
            pairs.len(),
            lora_path.display()
        );
        Some(pairs)
    } else {
        None
    };
    let mut lora_matched = BTreeSet::new();

    if is_hf_dir {
        let mut st = SafeTensorsSource::open(&args.input)?;
        if config.arch == ModelArch::DeepSeekV41 {
            if lora_pairs.is_some() {
                bail!("--lora fold-in is not yet supported for DeepSeekV41 HF checkpoints");
            }
            quantize_hf_deepseek41(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                hessians.as_ref(),
                &mut writers,
                &args.output_dir,
                &metadata_json,
            )?;
        } else if config.arch == ModelArch::Ling3 {
            quantize_hf_ling3(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                hessians.as_ref(),
                &mut writers,
                lora_pairs.as_ref(),
                &mut lora_matched,
            )?;
        } else if config.arch == ModelArch::Hy4Flash {
            quantize_hf_hy4_flash(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                hessians.as_ref(),
                &mut writers,
                &args.output_dir,
                &metadata_json,
                lora_pairs.as_ref(),
                &mut lora_matched,
            )?;
        } else {
            quantize_hf_model(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                hessians.as_ref(),
                &mut writers,
                lora_pairs.as_ref(),
                &mut lora_matched,
            )?;
        }
    } else {
        let gguf = GgufFile::open(&args.input)?;
        quantize_gguf_model(
            &gguf,
            &config,
            &resolved,
            imatrix.as_ref(),
            hessians.as_ref(),
            &mut writers,
            lora_pairs.as_ref(),
            &mut lora_matched,
        )?;
    }

    if let Some(pairs) = &lora_pairs {
        if lora_matched.is_empty() {
            bail!(
                "none of the {} LoRA adapter tensors matched model weights",
                pairs.len()
            );
        }
        let unmatched: Vec<&str> = pairs
            .keys()
            .filter(|k| !lora_matched.contains(*k))
            .map(String::as_str)
            .collect();
        if !unmatched.is_empty() {
            tracing::warn!(
                unmatched = unmatched.len(),
                sample = ?&unmatched[..unmatched.len().min(8)],
                "some LoRA adapter keys did not match quantized tensors"
            );
        }
        println!(
            "folded {}/{} LoRA tensors into quantized weights",
            lora_matched.len(),
            pairs.len()
        );
    }

    for (rank, w) in writers.into_iter().enumerate() {
        let header = w.finish()?;
        let payload_bytes: u64 = header.tensors.iter().map(|t| t.total_bytes()).sum();
        let out_path = args
            .output_dir
            .join(dubu_core::core::weight_filename(rank, args.tp));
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
