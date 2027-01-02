//! Native diffusion DiT benchmark runner (`dubu bench media`).

mod budget;
mod cells;
#[cfg(test)]
mod tests;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_models::models::diffusion::flux3_klein::Flux3KleinConfig;
use serde::{Deserialize, Serialize};

use self::budget::{
    MediaModel, bytes_to_gib, estimate_full_weight_bytes, estimate_step_flops, parse_formats,
    parse_models, validate_max_weight_gib, validate_measurement_params,
};
use self::cells::{BenchParams, run_cell_with_fallback, teacache_proxy};

const SCHEMA_VERSION: u32 = 1;

#[derive(Args, Clone, Debug)]
pub(crate) struct BenchMediaArgs {
    /// Comma-separated diffusion models: flux3-klein, krea2-turbo, minimax-h3, or all
    #[arg(long, default_value = "flux3-klein,krea2-turbo")]
    pub models: String,
    /// Comma-separated weight formats: bf16, int8 (W8A8 convrot G=256), fp8 (E4M3 scaled)
    #[arg(long, default_value = "bf16,int8,fp8")]
    pub formats: String,
    /// Square pixel resolution for the latent grid (positive multiple of 16, <= 4096)
    #[arg(long, default_value_t = 512)]
    pub resolution: u32,
    /// Text conditioning token count (1..=4096)
    #[arg(long, default_value_t = 256)]
    pub txt_len: usize,
    /// Timed denoising steps per benchmark cell (1..=1024)
    #[arg(long, default_value_t = 2)]
    pub steps: usize,
    /// Warmup denoising steps per benchmark cell (0..=64, 0 disables)
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Report TeaCache decision overhead and proxy skip rate for flux3-klein
    #[arg(long, default_value_t = false)]
    pub teacache: bool,
    /// Skip cells whose full estimated weight VRAM exceeds this GiB budget
    #[arg(long)]
    pub max_weight_gib: Option<f64>,
    /// Write the JSON report to this path in addition to stdout
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MediaBenchReport {
    schema_version: u32,
    device_name: String,
    backend: String,
    synthetic_weights: bool,
    resolution: u32,
    img_len: usize,
    txt_len: usize,
    steps_timed: usize,
    /// Warmup denoising steps executed per cell before timing.
    warmup: usize,
    results: Vec<MediaBenchRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MediaBenchRow {
    model: String,
    format: String,
    status: String,
    cold_pool_blocks: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fallback_reason: Option<String>,
    s_per_step: Option<f64>,
    effective_tflops: Option<f64>,
    weight_vram_gib: f64,
    std_steps: usize,
    projected_full_gen_s: Option<f64>,
    /// Synthetic 15-step proxy, emitted only on successful flux3-klein cells.
    teacache_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacache_decision_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacache_synthetic_proxy: Option<bool>,
    error: Option<String>,
}

fn cell_teacache_fields(
    model: MediaModel,
    status: &str,
    metrics: Option<(f64, f64)>,
) -> (Option<f64>, Option<f64>, Option<bool>) {
    if status != "ok" || model != MediaModel::Flux3Klein {
        return (None, None, None);
    }
    match metrics {
        Some((hit_rate, decision_ms)) => (Some(hit_rate), Some(decision_ms), Some(true)),
        None => (None, None, None),
    }
}

fn ensure_report_success(report: &MediaBenchReport) -> Result<()> {
    let ok_count = report
        .results
        .iter()
        .filter(|row| row.status == "ok")
        .count();
    let error_count = report
        .results
        .iter()
        .filter(|row| row.status == "error")
        .count();
    if error_count > 0 && ok_count == 0 {
        bail!("all {error_count} executed benchmark cells failed (0 succeeded)");
    }
    Ok(())
}

fn write_output_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow!("output path {} has no file name", path.display()))?;
    let tmp_path = path.with_file_name(format!(
        ".{}.tmp.{}",
        file_name.to_string_lossy(),
        std::process::id()
    ));
    let write_result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)
            .with_context(|| format!("create temporary output {}", tmp_path.display()))?;
        file.write_all(text.as_bytes())
            .with_context(|| format!("write temporary output {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("flush temporary output {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("sync temporary output {}", tmp_path.display()))?;
        drop(file);
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "replace {} with temporary output {}",
                path.display(),
                tmp_path.display()
            )
        })?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

pub(crate) fn cmd_bench_media(args: BenchMediaArgs, backend_arg: &str, json: bool) -> Result<()> {
    let report = run_bench_media_inner(args, backend_arg, json, true)?;
    ensure_report_success(&report)
}

pub(crate) fn run_bench_media_json(
    args: BenchMediaArgs,
    backend_arg: &str,
) -> Result<serde_json::Value> {
    let report = run_bench_media_inner(args, backend_arg, true, false)?;
    ensure_report_success(&report)?;
    serde_json::to_value(report).context("serialize media benchmark report")
}

fn run_bench_media_inner(
    args: BenchMediaArgs,
    backend_arg: &str,
    json: bool,
    emit_stdout: bool,
) -> Result<MediaBenchReport> {
    let models = parse_models(&args.models)?;
    let formats = parse_formats(&args.formats)?;
    let img_len =
        validate_measurement_params(args.resolution, args.txt_len, args.steps, args.warmup)?;
    validate_max_weight_gib(args.max_weight_gib)?;

    let pref = BackendPreference::parse(backend_arg)?;
    let dev = Arc::new(Device::init(pref).context("failed to initialize CubeCL UMA device")?);
    let params = BenchParams {
        resolution: args.resolution,
        img_len,
        txt_len: args.txt_len,
        steps: args.steps,
        warmup: args.warmup,
    };
    let teacache_metrics = if args.teacache {
        let cfg = Flux3KleinConfig::f3_image_small();
        Some(teacache_proxy(cfg.hidden_size))
    } else {
        None
    };

    let mut results = Vec::with_capacity(models.len() * formats.len());
    for model in &models {
        let std_steps = model.std_steps();
        let step_flops = estimate_step_flops(*model, img_len, args.txt_len)?;
        for format in &formats {
            let estimated_gib = bytes_to_gib(estimate_full_weight_bytes(*model, *format)?);
            if let Some(cap) = args.max_weight_gib
                && estimated_gib > cap
            {
                let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                    cell_teacache_fields(*model, "skipped_budget", teacache_metrics);
                results.push(MediaBenchRow {
                    model: model.name().to_owned(),
                    format: format.name().to_owned(),
                    status: "skipped_budget".to_owned(),
                    cold_pool_blocks: 0,
                    fallback_reason: None,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: estimated_gib,
                    std_steps,
                    projected_full_gen_s: None,
                    teacache_hit_rate,
                    teacache_decision_ms,
                    teacache_synthetic_proxy,
                    error: None,
                });
                continue;
            }
            match run_cell_with_fallback(&dev, *model, *format, &params) {
                Ok(outcome) => {
                    let eff_tflops = step_flops / (outcome.s_per_step * 1e12);
                    let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                        cell_teacache_fields(*model, "ok", teacache_metrics);
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "ok".to_owned(),
                        cold_pool_blocks: outcome.cold_pool_blocks,
                        fallback_reason: outcome.fallback_reason,
                        s_per_step: Some(outcome.s_per_step),
                        effective_tflops: Some(eff_tflops),
                        weight_vram_gib: bytes_to_gib(outcome.weight_vram_bytes),
                        std_steps,
                        projected_full_gen_s: Some(outcome.s_per_step * std_steps as f64),
                        teacache_hit_rate,
                        teacache_decision_ms,
                        teacache_synthetic_proxy,
                        error: None,
                    });
                }
                Err(failure) => {
                    let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                        cell_teacache_fields(*model, "error", teacache_metrics);
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "error".to_owned(),
                        cold_pool_blocks: 0,
                        fallback_reason: failure.fallback_reason,
                        s_per_step: None,
                        effective_tflops: None,
                        weight_vram_gib: estimated_gib,
                        std_steps,
                        projected_full_gen_s: None,
                        teacache_hit_rate,
                        teacache_decision_ms,
                        teacache_synthetic_proxy,
                        error: Some(failure.error),
                    });
                }
            }
        }
    }

    let report = MediaBenchReport {
        schema_version: SCHEMA_VERSION,
        device_name: dev.profile.name.clone(),
        backend: dev.profile.backend_name.clone(),
        synthetic_weights: true,
        resolution: args.resolution,
        img_len,
        txt_len: args.txt_len,
        steps_timed: args.steps,
        warmup: args.warmup,
        results,
    };

    if json && emit_stdout {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    if let Some(path) = &args.output {
        let mut text = serde_json::to_string_pretty(&report)?;
        text.push('\n');
        write_output_atomic(path, &text)?;
    }
    if !json && emit_stdout {
        print_human_report(&report, teacache_metrics);
    }
    Ok(report)
}

fn print_human_report(report: &MediaBenchReport, teacache: Option<(f64, f64)>) {
    println!(
        "Diffusion media bench ({}) on {} [synthetic weights]",
        report.backend, report.device_name
    );
    println!(
        "resolution={}px grid={}x{} img_len={} txt_len={} timed_steps={} warmup={}",
        report.resolution,
        report.resolution / 16,
        report.resolution / 16,
        report.img_len,
        report.txt_len,
        report.steps_timed,
        report.warmup
    );
    if let Some((hit_rate, decision_ms)) = teacache {
        println!(
            "TeaCache (flux3-klein balanced, 15-step synthetic proxy): skip_rate={:.1}% decision_overhead={:.4} ms",
            hit_rate * 100.0,
            decision_ms
        );
    }
    println!(
        "{:<12} {:<6} {:<15} {:>5} {:>10} {:>10} {:>11} {:>12} {:>9}",
        "MODEL",
        "FORMAT",
        "STATUS",
        "POOL",
        "S/STEP",
        "TFLOPS",
        "WEIGHT_GIB",
        "FULL_GEN_S",
        "TC_HIT"
    );
    for row in &report.results {
        let s_per_step = row
            .s_per_step
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "-".to_owned());
        let tflops = row
            .effective_tflops
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_owned());
        let full_gen = row
            .projected_full_gen_s
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_owned());
        let tc_hit = row
            .teacache_hit_rate
            .map(|v| format!("{:.1}%", v * 100.0))
            .unwrap_or_else(|| "-".to_owned());
        println!(
            "{:<12} {:<6} {:<15} {:>5} {:>10} {:>10} {:>11.2} {:>12} {:>9}",
            row.model,
            row.format,
            row.status,
            row.cold_pool_blocks,
            s_per_step,
            tflops,
            row.weight_vram_gib,
            full_gen,
            tc_hit
        );
    }
    for row in &report.results {
        if let Some(error) = &row.error {
            println!("error {}/{}: {error}", row.model, row.format);
        }
    }
}
