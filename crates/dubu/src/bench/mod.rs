//! Roofline, micro, layer, parity, and external benchmark harnesses for DUBU.

pub mod acts;
pub mod behavioral;
pub mod corpora;
pub mod external;
pub mod gate;
pub mod layer_bench;
pub mod logits;
pub mod micro;
pub mod pareto;
pub mod perf;
pub mod quant_metrics;
pub mod report;
pub mod schema;
mod snapshot_io;
pub mod stats;
pub mod target;

use std::path::PathBuf;

use anyhow::{Result, bail};

use crate::bench::behavioral::{RulerConfig, run_behavioral_suite};
use crate::bench::corpora::{EvalCorpus, GreedyPromptSpec, corpus_hash_map};
use crate::bench::external::ExternalHarnessResult;
use crate::bench::layer_bench::{EvalScope, LayerBenchConfig, run_layer_bench_suite};
use crate::bench::perf::{PerfConfig, run_perf_suite};
use crate::bench::quant_metrics::{QuantEvalConfig, run_quant_suite, snapshot_reference_logits};
use crate::bench::schema::{BenchmarkRun, EvalScopeMeta};
use crate::bench::target::Target;

#[derive(Debug, Clone)]
pub struct PipelineTiers {
    pub perf: bool,
    pub quant: bool,
    pub behavioral: bool,
    pub layers: bool,
}

impl Default for PipelineTiers {
    fn default() -> Self {
        Self {
            perf: true,
            quant: true,
            behavioral: true,
            layers: false,
        }
    }
}

impl PipelineTiers {
    pub fn parse(spec: &str) -> Result<Self> {
        let lower = spec.trim().to_ascii_lowercase();
        if lower == "all" {
            return Ok(Self::default());
        }
        let mut t = Self {
            perf: false,
            quant: false,
            behavioral: false,
            layers: false,
        };
        for part in lower.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match part {
                "perf" | "performance" => t.perf = true,
                "quant" | "fidelity" | "quality" => t.quant = true,
                "behavioral" | "behavior" | "ruler" => t.behavioral = true,
                "layer" | "layers" | "partial" | "profile" => t.layers = true,
                other => {
                    bail!("unknown tier '{other}' (expected all, perf, quant, behavioral, layers)")
                }
            }
        }
        if !t.perf && !t.quant && !t.behavioral && !t.layers {
            bail!("at least one benchmark tier must be enabled");
        }
        Ok(t)
    }
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub tiers: PipelineTiers,
    pub perf: PerfConfig,
    pub quant: QuantEvalConfig,
    pub ruler: RulerConfig,
    pub corpora: Vec<EvalCorpus>,
    pub greedy_prompts: Vec<GreedyPromptSpec>,
    pub ref_logits_path: Option<PathBuf>,
    pub save_logits_path: Option<PathBuf>,
    pub external_results: Vec<ExternalHarnessResult>,
    pub layer_bench: Option<LayerBenchConfig>,
}

/// Execute the configured benchmark pipeline against a native `dubu-engine` or HTTP target.
pub async fn run_pipeline(target: &Target<'_>, cfg: &PipelineConfig) -> Result<BenchmarkRun> {
    let hashes = corpus_hash_map(&cfg.corpora);
    let mut run = match target {
        Target::Native(nat) => {
            let mut r = BenchmarkRun::new(&nat.label, nat.provenance(hashes));
            r.memory = Some(nat.memory_footprint());
            r.scope = Some(EvalScopeMeta {
                scope: cfg
                    .layer_bench
                    .as_ref()
                    .map_or(EvalScope::Full, |l| l.scope),
                original_n_layers: nat.engine.original_n_layers(),
                loaded_n_layers: nat.engine.loaded_n_layers(),
                selected_layers: cfg
                    .layer_bench
                    .as_ref()
                    .and_then(|l| l.layer_selection.resolve(nat.engine.loaded_n_layers()).ok())
                    .unwrap_or_else(|| (0..nat.engine.loaded_n_layers()).collect()),
            });
            r
        }
        Target::Http(http) => BenchmarkRun::new(&http.label, http.provenance(hashes)),
    };

    if let (Target::Native(nat), Some(save_path)) = (target, &cfg.save_logits_path) {
        snapshot_reference_logits(nat, &cfg.corpora, &cfg.quant, save_path)?;
    }

    if cfg.tiers.layers {
        let Target::Native(nat) = target else {
            bail!("per-layer / partial-model benchmarking requires a native GGUF/.uma target");
        };
        let layer_cfg = cfg.layer_bench.clone().unwrap_or_default();
        let layer_res = run_layer_bench_suite(nat, &layer_cfg)?;
        run.scope = Some(EvalScopeMeta {
            scope: layer_res.scope,
            original_n_layers: layer_res.original_n_layers,
            loaded_n_layers: layer_res.loaded_n_layers,
            selected_layers: layer_res.selected_layers.clone(),
        });
        run.layers = Some(layer_res);
    }

    if cfg.tiers.perf {
        run.perf = Some(run_perf_suite(target, &cfg.perf).await?);
    }

    if cfg.tiers.quant {
        let ref_path = cfg.ref_logits_path.as_deref();
        run.quant = Some(
            run_quant_suite(
                target,
                &cfg.corpora,
                &cfg.greedy_prompts,
                &cfg.quant,
                ref_path,
                &cfg.perf.slo,
            )
            .await?,
        );
    }

    if cfg.tiers.behavioral {
        run.behavioral = Some(run_behavioral_suite(target, &cfg.ruler, &cfg.perf.slo).await?);
    }

    run.external = cfg.external_results.clone();
    Ok(run)
}
