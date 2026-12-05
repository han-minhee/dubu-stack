use serde::{Deserialize, Serialize};

use crate::schema::{BenchmarkRun, finite_or_zero};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierPoint {
    pub label: String,
    pub run_id: String,
    pub model_bytes: Option<u64>,
    pub effective_bpw: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub goodput_req_s: Option<f64>,
    pub kld_mean: Option<f64>,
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

/// Compute multi-objective Pareto frontier over `(size, speed, quality error)`.
pub fn compute_pareto_frontier(runs: &[BenchmarkRun]) -> FrontierReport {
    let mut points: Vec<FrontierPoint> = runs
        .iter()
        .map(|run| {
            let model_bytes = run
                .memory
                .as_ref()
                .map(|m| m.gpu_weight_bytes.max(m.model_file_bytes))
                .or(run.provenance.model_file_bytes);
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
            let ppl = run
                .quant
                .as_ref()
                .and_then(|q| (q.overall_ppl > 0.0).then_some(q.overall_ppl));
            let behavioral_score_pct = run.behavioral.as_ref().map(|b| b.overall_accuracy_pct);
            FrontierPoint {
                label: run.label.clone(),
                run_id: run.run_id.clone(),
                model_bytes,
                effective_bpw,
                decode_tok_s,
                goodput_req_s,
                kld_mean,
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
            if dominates(&points[j], &points[i]) {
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
        .filter_map(|p| size_objective(p).map(|s| (p.label.clone(), s)))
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

fn size_objective(p: &FrontierPoint) -> Option<f64> {
    p.model_bytes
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

fn dominates(a: &FrontierPoint, b: &FrontierPoint) -> bool {
    let mut compared = false;
    let mut strictly_better = false;

    if let (Some(sa), Some(sb)) = (size_objective(a), size_objective(b)) {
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
