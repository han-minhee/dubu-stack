use serde::{Deserialize, Serialize};

use crate::bench::schema::{BenchmarkRun, finite_or_zero};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierPoint {
    pub label: String,
    pub run_id: String,
    pub model_bytes: Option<u64>,
    #[serde(default)]
    pub kv_cache_bytes: Option<u64>,
    #[serde(default)]
    pub total_resident_bytes: Option<u64>,
    pub effective_bpw: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub goodput_req_s: Option<f64>,
    pub kld_mean: Option<f64>,
    #[serde(default)]
    pub kld_p99: Option<f64>,
    pub ppl: Option<f64>,
    pub behavioral_score_pct: Option<f64>,
    pub is_pareto_optimal: bool,
    pub dominated_by: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierReport {
    pub points: Vec<FrontierPoint>,
    pub pareto_optimal_labels: Vec<String>,
    pub fastest_label: Option<String>,
    pub smallest_label: Option<String>,
    pub highest_fidelity_label: Option<String>,
    pub best_behavioral_label: Option<String>,
}

/// Compute multi-objective Pareto frontier over `(weight size, speed, quality error)`.
pub fn compute_pareto_frontier(runs: &[BenchmarkRun]) -> FrontierReport {
    compute_memory_matched_pareto_frontier(runs, false)
}

/// Compute multi-objective Pareto frontier, optionally including KV cache + scratch
/// (`total_resident_bytes`) in the size objective for ICLR 2026 memory-matched evaluation.
pub fn compute_memory_matched_pareto_frontier(
    runs: &[BenchmarkRun],
    include_kv_in_size: bool,
) -> FrontierReport {
    let mut points: Vec<FrontierPoint> = runs
        .iter()
        .map(|run| {
            let model_bytes = run
                .memory
                .as_ref()
                .map(|m| m.gpu_weight_bytes.max(m.model_file_bytes))
                .or(run.provenance.model_file_bytes);
            let kv_cache_bytes = run.memory.as_ref().map(|m| m.kv_cache_bytes);
            let total_resident_bytes = run.memory.as_ref().map(|m| {
                if m.total_resident_bytes > 0 {
                    m.total_resident_bytes
                } else {
                    m.gpu_weight_bytes + m.kv_cache_bytes + m.scratch_bytes
                }
            });
            let effective_bpw = run
                .memory
                .as_ref()
                .and_then(|m| m.estimated_bpw)
                .or(run.provenance.effective_bpw);
            let decode_tok_s = run.perf.as_ref().map(|p| p.headline_decode_tok_s);
            let goodput_req_s = run.perf.as_ref().map(|p| p.headline_goodput_req_s);
            let kld_mean = run
                .quant
                .as_ref()
                .and_then(|q| q.overall_ref_cmp.as_ref().map(|r| r.kld_mean));
            let kld_p99 = run
                .quant
                .as_ref()
                .and_then(|q| q.overall_ref_cmp.as_ref().map(|r| r.kld_p99));
            let ppl = run
                .quant
                .as_ref()
                .and_then(|q| (q.overall_ppl > 0.0).then_some(q.overall_ppl));
            let behavioral_score_pct = run.behavioral.as_ref().map(|b| b.overall_accuracy_pct);
            FrontierPoint {
                label: run.label.clone(),
                run_id: run.run_id.clone(),
                model_bytes,
                kv_cache_bytes,
                total_resident_bytes,
                effective_bpw,
                decode_tok_s,
                goodput_req_s,
                kld_mean,
                kld_p99,
                ppl,
                behavioral_score_pct,
                is_pareto_optimal: true,
                dominated_by: Vec::new(),
            }
        })
        .collect();

    for i in 0..points.len() {
        let mut dom = Vec::new();
        for j in 0..points.len() {
            if i == j {
                continue;
            }
            if dominates(&points[j], &points[i], include_kv_in_size) {
                dom.push(points[j].label.clone());
            }
        }
        points[i].is_pareto_optimal = dom.is_empty();
        points[i].dominated_by = dom;
    }

    let pareto_optimal_labels = points
        .iter()
        .filter(|p| p.is_pareto_optimal)
        .map(|p| p.label.clone())
        .collect();

    let fastest_label = points
        .iter()
        .filter_map(|p| p.decode_tok_s.map(|s| (p.label.clone(), s)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(l, _)| l);

    let smallest_label = points
        .iter()
        .filter_map(|p| size_objective(p, include_kv_in_size).map(|s| (p.label.clone(), s)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(l, _)| l);

    let highest_fidelity_label = points
        .iter()
        .filter_map(|p| error_objective(p).map(|e| (p.label.clone(), e)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(l, _)| l);

    let best_behavioral_label = points
        .iter()
        .filter_map(|p| p.behavioral_score_pct.map(|b| (p.label.clone(), b)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(l, _)| l);

    FrontierReport {
        points,
        pareto_optimal_labels,
        fastest_label,
        smallest_label,
        highest_fidelity_label,
        best_behavioral_label,
    }
}

fn size_objective(p: &FrontierPoint, include_kv_in_size: bool) -> Option<f64> {
    let bytes_opt = if include_kv_in_size {
        p.total_resident_bytes
            .filter(|&b| b > 0)
            .or_else(|| p.model_bytes.map(|m| m + p.kv_cache_bytes.unwrap_or(0)))
    } else {
        p.model_bytes
    };
    bytes_opt
        .filter(|&b| b > 0)
        .map(|b| b as f64)
        .or(p.effective_bpw)
        .map(finite_or_zero)
}

fn speed_objective(p: &FrontierPoint) -> Option<f64> {
    p.decode_tok_s
        .filter(|&v| v > 0.0)
        .or(p.goodput_req_s.filter(|&v| v > 0.0))
        .map(finite_or_zero)
}

fn error_objective(p: &FrontierPoint) -> Option<f64> {
    p.kld_mean
        .or(p.ppl)
        .or_else(|| p.behavioral_score_pct.map(|b| 100.0 - b))
        .map(finite_or_zero)
}

fn dominates(a: &FrontierPoint, b: &FrontierPoint, include_kv_in_size: bool) -> bool {
    let mut compared = false;
    let mut strictly_better = false;

    if let (Some(sa), Some(sb)) = (
        size_objective(a, include_kv_in_size),
        size_objective(b, include_kv_in_size),
    ) {
        compared = true;
        if sa > sb {
            return false;
        }
        if sa < sb {
            strictly_better = true;
        }
    }

    if let (Some(va), Some(vb)) = (speed_objective(a), speed_objective(b)) {
        compared = true;
        if va < vb {
            return false;
        }
        if va > vb {
            strictly_better = true;
        }
    }

    if let (Some(ea), Some(eb)) = (error_objective(a), error_objective(b)) {
        compared = true;
        if ea > eb {
            return false;
        }
        if ea < eb {
            strictly_better = true;
        }
    }

    compared && strictly_better
}
