use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::bench::behavioral::{
    BehavioralComparison, ReasoningLengthComparison, compare_behavioral,
};
use crate::bench::layer_bench::{LayerComparison, compare_layer_suites};
use crate::bench::quant_metrics::{
    GreedyAgreementSummary, compare_greedy_trajectories, paired_nll_bootstrap,
};
use crate::bench::schema::{BenchmarkRun, finite_or_zero};
use crate::bench::stats::{McNemarResult, PairedBootstrapCi, mcnemar_exact};

#[derive(Debug, Clone, Copy)]
enum GateCmp {
    Le,
    Ge,
}

fn push_missing_check(
    checks: &mut Vec<GateCheckResult>,
    name: &str,
    threshold: String,
    detail: &str,
) {
    checks.push(GateCheckResult {
        name: name.to_owned(),
        measured: "missing".to_owned(),
        threshold,
        passed: false,
        detail: detail.to_owned(),
    });
}

fn push_non_finite_check(
    checks: &mut Vec<GateCheckResult>,
    name: &str,
    threshold: String,
    detail: &str,
) {
    checks.push(GateCheckResult {
        name: name.to_owned(),
        measured: "non-finite".to_owned(),
        threshold,
        passed: false,
        detail: detail.to_owned(),
    });
}

#[allow(clippy::too_many_arguments)]
fn push_checked_metric(
    checks: &mut Vec<GateCheckResult>,
    name: &str,
    metric: Option<f64>,
    threshold: Option<f64>,
    cmp: GateCmp,
    measured: impl FnOnce(f64) -> String,
    threshold_text: impl FnOnce(f64) -> String,
    detail: impl FnOnce(f64) -> String,
    missing_detail: &str,
) {
    let Some(th) = threshold else {
        return;
    };
    let threshold = threshold_text(th);
    let Some(value) = metric else {
        push_missing_check(checks, name, threshold, missing_detail);
        return;
    };
    if !value.is_finite() {
        push_non_finite_check(
            checks,
            name,
            threshold,
            &format!("{name} metric is non-finite"),
        );
        return;
    }
    let passed = match cmp {
        GateCmp::Le => value <= th,
        GateCmp::Ge => value >= th,
    };
    checks.push(GateCheckResult {
        name: name.to_owned(),
        measured: measured(value),
        threshold,
        passed,
        detail: detail(value),
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GatePreset {
    StrictQuant,
    Production4Bit,
    Sub4BitQuant,
    KvQuant,
    EngineParity,
}

impl GatePreset {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "strict" | "strict-quant" => Ok(Self::StrictQuant),
            "prod-4bit" | "production-4bit" | "anti-collapse" => Ok(Self::Production4Bit),
            "sub4" | "sub4bit" | "sub4bit-quant" => Ok(Self::Sub4BitQuant),
            "kv" | "kv-quant" => Ok(Self::KvQuant),
            "parity" | "engine-parity" => Ok(Self::EngineParity),
            other => bail!(
                "unknown gate preset '{other}' (expected strict-quant, prod-4bit, sub4bit-quant, kv-quant, engine-parity)"
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatePolicy {
    pub name: String,
    pub max_ppl_rel_increase: Option<f64>,
    #[serde(default)]
    pub max_domain_ppl_rel_increase: Option<f64>,
    pub max_kld_mean: Option<f64>,
    #[serde(default)]
    pub max_kld_p95: Option<f64>,
    pub max_kld_p99: Option<f64>,
    #[serde(default)]
    pub max_kld_max: Option<f64>,
    pub max_top1_flip_rate: Option<f64>,
    pub min_greedy_exact_match: Option<f64>,
    pub max_ruler_drop_pp: Option<f64>,
    pub max_behavioral_drop_pp: Option<f64>,
    pub max_json_schema_drop_pp: Option<f64>,
    #[serde(default)]
    pub max_tool_call_drop_pp: Option<f64>,
    pub max_degeneracy_rate: Option<f64>,
    pub max_external_drop_pp: Option<f64>,
    pub min_slo_attainment_pct: Option<f64>,
    #[serde(default)]
    pub max_layer_rel_l2: Option<f64>,
    #[serde(default)]
    pub min_layer_sqnr_db: Option<f64>,
    pub allow_kv_change: bool,
    pub allow_engine_change: bool,
    pub allow_backend_change: bool,
}

impl GatePolicy {
    pub fn from_preset(preset: GatePreset) -> Self {
        match preset {
            GatePreset::StrictQuant => Self {
                name: "strict-quant".to_owned(),
                max_ppl_rel_increase: Some(0.01),
                max_domain_ppl_rel_increase: None,
                max_kld_mean: Some(0.015),
                max_kld_p95: None,
                max_kld_p99: Some(0.15),
                max_kld_max: Some(1.5),
                max_top1_flip_rate: Some(0.05),
                min_greedy_exact_match: Some(0.50),
                max_ruler_drop_pp: Some(2.0),
                max_behavioral_drop_pp: Some(2.0),
                max_json_schema_drop_pp: Some(0.0),
                max_tool_call_drop_pp: None,
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.05),
                min_layer_sqnr_db: Some(26.0),
                allow_kv_change: false,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::Production4Bit => Self {
                name: "prod-4bit".to_owned(),
                max_ppl_rel_increase: Some(0.015),
                max_domain_ppl_rel_increase: Some(0.02),
                max_kld_mean: Some(0.035),
                max_kld_p95: Some(0.15),
                max_kld_p99: Some(0.30),
                max_kld_max: Some(3.0),
                max_top1_flip_rate: Some(0.08),
                min_greedy_exact_match: Some(0.40),
                max_ruler_drop_pp: Some(2.0),
                max_behavioral_drop_pp: Some(2.0),
                max_json_schema_drop_pp: Some(1.0),
                max_tool_call_drop_pp: Some(1.0),
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(1.0),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.08),
                min_layer_sqnr_db: Some(20.0),
                allow_kv_change: false,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::Sub4BitQuant => Self {
                name: "sub4bit-quant".to_owned(),
                max_ppl_rel_increase: Some(0.05),
                max_domain_ppl_rel_increase: None,
                max_kld_mean: Some(0.06),
                max_kld_p95: None,
                max_kld_p99: Some(0.45),
                max_kld_max: Some(6.0),
                max_top1_flip_rate: Some(0.15),
                min_greedy_exact_match: Some(0.25),
                max_ruler_drop_pp: Some(5.0),
                max_behavioral_drop_pp: Some(5.0),
                max_json_schema_drop_pp: Some(5.0),
                max_tool_call_drop_pp: None,
                max_degeneracy_rate: Some(0.05),
                max_external_drop_pp: Some(2.0),
                min_slo_attainment_pct: Some(90.0),
                max_layer_rel_l2: Some(0.15),
                min_layer_sqnr_db: Some(16.0),
                allow_kv_change: false,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::KvQuant => Self {
                name: "kv-quant".to_owned(),
                max_ppl_rel_increase: Some(0.01),
                max_domain_ppl_rel_increase: None,
                max_kld_mean: Some(0.01),
                max_kld_p95: None,
                max_kld_p99: Some(0.12),
                max_kld_max: Some(1.5),
                max_top1_flip_rate: Some(0.04),
                min_greedy_exact_match: Some(0.50),
                max_ruler_drop_pp: Some(1.5),
                max_behavioral_drop_pp: Some(2.0),
                max_json_schema_drop_pp: Some(0.0),
                max_tool_call_drop_pp: None,
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.05),
                min_layer_sqnr_db: Some(26.0),
                allow_kv_change: true,
                allow_engine_change: false,
                allow_backend_change: false,
            },
            GatePreset::EngineParity => Self {
                name: "engine-parity".to_owned(),
                max_ppl_rel_increase: Some(0.005),
                max_domain_ppl_rel_increase: None,
                max_kld_mean: Some(0.005),
                max_kld_p95: None,
                max_kld_p99: Some(0.08),
                max_kld_max: Some(0.8),
                max_top1_flip_rate: Some(0.02),
                min_greedy_exact_match: Some(0.75),
                max_ruler_drop_pp: Some(1.0),
                max_behavioral_drop_pp: Some(1.0),
                max_json_schema_drop_pp: Some(0.0),
                max_tool_call_drop_pp: None,
                max_degeneracy_rate: Some(0.02),
                max_external_drop_pp: Some(0.5),
                min_slo_attainment_pct: Some(95.0),
                max_layer_rel_l2: Some(0.02),
                min_layer_sqnr_db: Some(34.0),
                allow_kv_change: false,
                allow_engine_change: true,
                allow_backend_change: true,
            },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProvenanceCheckOptions {
    pub allow_kv_change: bool,
    pub allow_engine_change: bool,
    pub allow_backend_change: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfDelta {
    pub decode_speedup: f64,
    pub prefill_speedup: f64,
    pub ttft_p50_ratio: f64,
    pub itl_p95_ratio: f64,
    pub goodput_ratio: f64,
    pub memory_ratio: Option<f64>,
    pub candidate_min_slo_attainment_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantDelta {
    pub baseline_ppl: f64,
    pub candidate_ppl: f64,
    pub ppl_rel_increase: f64,
    pub nll_bootstrap_ci: Option<PairedBootstrapCi>,
    pub per_domain_ppl_rel: BTreeMap<String, f64>,
    #[serde(default)]
    pub worst_domain_ppl_rel: Option<(String, f64)>,
    pub kld_mean: Option<f64>,
    #[serde(default)]
    pub kld_p95: Option<f64>,
    pub kld_p99: Option<f64>,
    #[serde(default)]
    pub kld_max: Option<f64>,
    pub jsd_mean: Option<f64>,
    pub top1_flip_rate: Option<f64>,
    pub greedy_agreement: Option<GreedyAgreementSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemediationAdvice {
    pub symptom: String,
    pub root_cause: String,
    pub targeted_fix: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalMetricDelta {
    pub suite_name: String,
    pub metric_name: String,
    pub baseline: f64,
    pub candidate: f64,
    pub delta_pp: f64,
    pub mcnemar: Option<McNemarResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateCheckResult {
    pub name: String,
    pub measured: String,
    pub threshold: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonReport {
    pub policy_name: String,
    pub baseline_label: String,
    pub baseline_run_id: String,
    pub candidate_label: String,
    pub candidate_run_id: String,
    pub provenance_ok: bool,
    pub provenance_issues: Vec<String>,
    pub perf_delta: Option<PerfDelta>,
    pub quant_delta: Option<QuantDelta>,
    pub behavioral_delta: Option<BehavioralComparison>,
    #[serde(default)]
    pub reasoning_delta: Option<ReasoningLengthComparison>,
    #[serde(default)]
    pub layer_delta: Option<LayerComparison>,
    pub external_deltas: Vec<ExternalMetricDelta>,
    pub gate_checks: Vec<GateCheckResult>,
    #[serde(default)]
    pub remediations: Vec<RemediationAdvice>,
    pub passed: bool,
}

/// Validate matched provenance and evaluate all applicable quality/performance gates.
pub fn compare_runs(
    baseline: &BenchmarkRun,
    candidate: &BenchmarkRun,
    policy: &GatePolicy,
    prov_opts: &ProvenanceCheckOptions,
) -> ComparisonReport {
    let allow_kv = policy.allow_kv_change || prov_opts.allow_kv_change;
    let allow_engine = policy.allow_engine_change || prov_opts.allow_engine_change;
    let allow_backend = policy.allow_backend_change || prov_opts.allow_backend_change;

    let provenance_issues =
        check_provenance(baseline, candidate, allow_kv, allow_engine, allow_backend);
    let provenance_ok = provenance_issues.is_empty();

    let mut gate_checks = Vec::new();
    gate_checks.push(GateCheckResult {
        name: "provenance_match".to_owned(),
        measured: if provenance_ok {
            "matched".to_owned()
        } else {
            format!("{} mismatch(es)", provenance_issues.len())
        },
        threshold: "exact match on corpus/tokenizer/context".to_owned(),
        passed: provenance_ok,
        detail: if provenance_ok {
            "all invariant evaluation settings match".to_owned()
        } else {
            provenance_issues.join("; ")
        },
    });

    let perf_delta = compute_perf_delta(baseline, candidate);
    push_checked_metric(
        &mut gate_checks,
        "perf_slo_attainment",
        perf_delta
            .as_ref()
            .map(|pd| pd.candidate_min_slo_attainment_pct),
        policy.min_slo_attainment_pct,
        GateCmp::Ge,
        |v| format!("{v:.2}%"),
        |t| format!(">= {t:.2}%"),
        |_| "minimum SLO attainment across candidate performance cells".to_owned(),
        "performance SLO attainment metric missing",
    );

    let quant_delta = compute_quant_delta(baseline, candidate);
    if let Some(max_ppl) = policy.max_ppl_rel_increase {
        let threshold = format!("<= +{:.2}%", max_ppl * 100.0);
        let name = "quant_ppl_rel_increase";
        match &quant_delta {
            None => push_missing_check(
                &mut gate_checks,
                name,
                threshold,
                "quant fidelity metrics missing",
            ),
            Some(qd) => {
                let inputs_ok = qd.baseline_ppl.is_finite()
                    && qd.baseline_ppl > 0.0
                    && qd.candidate_ppl.is_finite()
                    && qd.candidate_ppl > 0.0;
                if !inputs_ok || !qd.ppl_rel_increase.is_finite() {
                    gate_checks.push(GateCheckResult {
                        name: name.to_owned(),
                        measured: if inputs_ok {
                            "non-finite".to_owned()
                        } else {
                            "invalid".to_owned()
                        },
                        threshold,
                        passed: false,
                        detail: format!(
                            "overall PPL {:.4} -> {:.4}",
                            qd.baseline_ppl, qd.candidate_ppl
                        ),
                    });
                } else {
                    gate_checks.push(GateCheckResult {
                        name: name.to_owned(),
                        measured: format!("{:+.3}%", qd.ppl_rel_increase * 100.0),
                        threshold,
                        passed: qd.ppl_rel_increase <= max_ppl,
                        detail: format!(
                            "overall PPL {:.4} -> {:.4}",
                            qd.baseline_ppl, qd.candidate_ppl
                        ),
                    });
                }
            }
        }
    }
    if let Some(max_dom_ppl) = policy.max_domain_ppl_rel_increase {
        let threshold = format!("<= +{:.2}%", max_dom_ppl * 100.0);
        let name = "quant_domain_ppl_rel_increase";
        match &quant_delta {
            None => push_missing_check(
                &mut gate_checks,
                name,
                threshold,
                "quant fidelity metrics missing",
            ),
            Some(qd) => {
                if let Some((dom, _)) = qd
                    .per_domain_ppl_rel
                    .iter()
                    .find(|(_, rel)| !rel.is_finite())
                {
                    push_non_finite_check(
                        &mut gate_checks,
                        name,
                        threshold,
                        &format!("domain {dom} PPL ratio is non-finite"),
                    );
                } else if let Some((dom, worst_rel)) = &qd.worst_domain_ppl_rel {
                    if !worst_rel.is_finite() {
                        push_non_finite_check(
                            &mut gate_checks,
                            name,
                            threshold,
                            &format!("domain {dom} PPL ratio is non-finite"),
                        );
                    } else {
                        gate_checks.push(GateCheckResult {
                            name: name.to_owned(),
                            measured: format!("{dom}: {:+.3}%", worst_rel * 100.0),
                            threshold,
                            passed: *worst_rel <= max_dom_ppl,
                            detail: "worst single-domain relative PPL increase".to_owned(),
                        });
                    }
                } else {
                    push_missing_check(
                        &mut gate_checks,
                        name,
                        threshold,
                        "no domain PPL metrics available",
                    );
                }
            }
        }
    }
    let quant_metric =
        |f: fn(&QuantDelta) -> Option<f64>| -> Option<f64> { quant_delta.as_ref().and_then(f) };
    push_checked_metric(
        &mut gate_checks,
        "quant_kld_mean",
        quant_metric(|qd| qd.kld_mean),
        policy.max_kld_mean,
        GateCmp::Le,
        |v| format!("{v:.6}"),
        |t| format!("<= {t:.6}"),
        |_| "mean forward KL divergence vs reference logits".to_owned(),
        "mean KLD metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "quant_kld_p95",
        quant_metric(|qd| qd.kld_p95),
        policy.max_kld_p95,
        GateCmp::Le,
        |v| format!("{v:.6}"),
        |t| format!("<= {t:.6}"),
        |_| "95th percentile tail KL divergence".to_owned(),
        "KLD p95 metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "quant_kld_p99",
        quant_metric(|qd| qd.kld_p99),
        policy.max_kld_p99,
        GateCmp::Le,
        |v| format!("{v:.6}"),
        |t| format!("<= {t:.6}"),
        |_| "99th percentile tail KL divergence".to_owned(),
        "KLD p99 metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "quant_kld_max",
        quant_metric(|qd| qd.kld_max),
        policy.max_kld_max,
        GateCmp::Le,
        |v| format!("{v:.6}"),
        |t| format!("<= {t:.6}"),
        |_| "maximum single-token forward KL divergence outlier".to_owned(),
        "max KLD metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "quant_top1_flip_rate",
        quant_metric(|qd| qd.top1_flip_rate),
        policy.max_top1_flip_rate,
        GateCmp::Le,
        |v| format!("{:.2}%", v * 100.0),
        |t| format!("<= {:.2}%", t * 100.0),
        |_| "fraction of tokens whose argmax decision flipped".to_owned(),
        "top-1 flip rate metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "quant_greedy_exact_match",
        quant_delta
            .as_ref()
            .and_then(|qd| qd.greedy_agreement.as_ref())
            .map(|ga| ga.exact_match_rate),
        policy.min_greedy_exact_match,
        GateCmp::Ge,
        |v| format!("{:.2}%", v * 100.0),
        |t| format!(">= {:.2}%", t * 100.0),
        |_| {
            quant_delta
                .as_ref()
                .and_then(|qd| qd.greedy_agreement.as_ref())
                .map_or_else(
                    || "no greedy trajectories compared".to_owned(),
                    |ga| {
                        format!(
                            "mean prefix {:.1} tok, token agreement {:.1}%",
                            ga.mean_prefix_match_tokens,
                            ga.token_level_agreement * 100.0
                        )
                    },
                )
        },
        "greedy exact-match agreement metric missing",
    );

    let behavioral_delta = match (&baseline.behavioral, &candidate.behavioral) {
        (Some(b), Some(c)) => {
            let cmp = compare_behavioral(b, c);
            if let Some(max_drop) = policy.max_behavioral_drop_pp {
                let threshold = format!("drop <= {max_drop:.2} pp");
                if !cmp.overall.net_delta_pp.is_finite() {
                    push_non_finite_check(
                        &mut gate_checks,
                        "behavioral_overall_drop",
                        threshold,
                        "behavioral overall net delta is non-finite",
                    );
                } else {
                    let drop = (-cmp.overall.net_delta_pp).max(0.0);
                    gate_checks.push(GateCheckResult {
                        name: "behavioral_overall_drop".to_owned(),
                        measured: format!("{:+.2} pp", cmp.overall.net_delta_pp),
                        threshold,
                        passed: drop <= max_drop,
                        detail: format!(
                            "McNemar p={:.4}, pass->fail={}, fail->pass={}",
                            cmp.overall.exact_p_value,
                            cmp.overall.pass_to_fail,
                            cmp.overall.fail_to_pass
                        ),
                    });
                }
            }
            if let Some(max_r_drop) = policy.max_ruler_drop_pp {
                let threshold = format!("drop <= {max_r_drop:.2} pp");
                match cmp.per_category.get("ruler") {
                    None => push_missing_check(
                        &mut gate_checks,
                        "behavioral_ruler_drop",
                        threshold,
                        "ruler behavioral category missing",
                    ),
                    Some(ruler_m) if !ruler_m.net_delta_pp.is_finite() => {
                        push_non_finite_check(
                            &mut gate_checks,
                            "behavioral_ruler_drop",
                            threshold,
                            "ruler behavioral net delta is non-finite",
                        );
                    }
                    Some(ruler_m) => {
                        let drop = (-ruler_m.net_delta_pp).max(0.0);
                        gate_checks.push(GateCheckResult {
                            name: "behavioral_ruler_drop".to_owned(),
                            measured: format!("{:+.2} pp", ruler_m.net_delta_pp),
                            threshold,
                            passed: drop <= max_r_drop,
                            detail: format!(
                                "RULER long-context flip rate {:.2}%",
                                ruler_m.flip_rate * 100.0
                            ),
                        });
                    }
                }
            }
            if let Some(max_j_drop) = policy.max_json_schema_drop_pp {
                let threshold = format!("drop <= {max_j_drop:.2} pp");
                match cmp.per_category.get("json_schema") {
                    None => push_missing_check(
                        &mut gate_checks,
                        "behavioral_json_schema_drop",
                        threshold,
                        "json_schema behavioral category missing",
                    ),
                    Some(json_m) if !json_m.net_delta_pp.is_finite() => {
                        push_non_finite_check(
                            &mut gate_checks,
                            "behavioral_json_schema_drop",
                            threshold,
                            "json_schema behavioral net delta is non-finite",
                        );
                    }
                    Some(json_m) => {
                        let drop = (-json_m.net_delta_pp).max(0.0);
                        gate_checks.push(GateCheckResult {
                            name: "behavioral_json_schema_drop".to_owned(),
                            measured: format!("{:+.2} pp", json_m.net_delta_pp),
                            threshold,
                            passed: drop <= max_j_drop,
                            detail: "strict raw JSON schema adherence".to_owned(),
                        });
                    }
                }
            }
            if let Some(max_t_drop) = policy.max_tool_call_drop_pp {
                let threshold = format!("drop <= {max_t_drop:.2} pp");
                match cmp.per_category.get("tool_call") {
                    None => push_missing_check(
                        &mut gate_checks,
                        "behavioral_tool_call_drop",
                        threshold,
                        "tool_call behavioral category missing",
                    ),
                    Some(tool_m) if !tool_m.net_delta_pp.is_finite() => {
                        push_non_finite_check(
                            &mut gate_checks,
                            "behavioral_tool_call_drop",
                            threshold,
                            "tool_call behavioral net delta is non-finite",
                        );
                    }
                    Some(tool_m) => {
                        let drop = (-tool_m.net_delta_pp).max(0.0);
                        gate_checks.push(GateCheckResult {
                            name: "behavioral_tool_call_drop".to_owned(),
                            measured: format!("{:+.2} pp", tool_m.net_delta_pp),
                            threshold,
                            passed: drop <= max_t_drop,
                            detail: "strict function/tool-call payload adherence".to_owned(),
                        });
                    }
                }
            }
            if let Some(max_degen) = policy.max_degeneracy_rate {
                let threshold = format!("<= {:.2}%", max_degen * 100.0);
                if !c.degeneracy_rate.is_finite() {
                    push_non_finite_check(
                        &mut gate_checks,
                        "behavioral_degeneracy_rate",
                        threshold,
                        "candidate behavioral degeneracy rate is non-finite",
                    );
                } else {
                    gate_checks.push(GateCheckResult {
                        name: "behavioral_degeneracy_rate".to_owned(),
                        measured: format!("{:.2}%", c.degeneracy_rate * 100.0),
                        threshold,
                        passed: c.degeneracy_rate <= max_degen,
                        detail: format!(
                            "{}/{} candidate behavioral outputs flagged degenerate",
                            c.degeneracy_count, c.total_tasks
                        ),
                    });
                }
            }
            Some(cmp)
        }
        _ => {
            if policy.max_behavioral_drop_pp.is_some() {
                push_missing_check(
                    &mut gate_checks,
                    "behavioral_overall_drop",
                    "drop <= behavioral suite".to_owned(),
                    "behavioral suite results missing",
                );
            }
            if let Some(max_r_drop) = policy.max_ruler_drop_pp {
                push_missing_check(
                    &mut gate_checks,
                    "behavioral_ruler_drop",
                    format!("drop <= {max_r_drop:.2} pp"),
                    "behavioral suite results missing",
                );
            }
            if let Some(max_j_drop) = policy.max_json_schema_drop_pp {
                push_missing_check(
                    &mut gate_checks,
                    "behavioral_json_schema_drop",
                    format!("drop <= {max_j_drop:.2} pp"),
                    "behavioral suite results missing",
                );
            }
            if let Some(max_t_drop) = policy.max_tool_call_drop_pp {
                push_missing_check(
                    &mut gate_checks,
                    "behavioral_tool_call_drop",
                    format!("drop <= {max_t_drop:.2} pp"),
                    "behavioral suite results missing",
                );
            }
            if let Some(max_degen) = policy.max_degeneracy_rate {
                push_missing_check(
                    &mut gate_checks,
                    "behavioral_degeneracy_rate",
                    format!("<= {:.2}%", max_degen * 100.0),
                    "behavioral suite results missing",
                );
            }
            None
        }
    };

    let external_deltas = compute_external_deltas(baseline, candidate);
    if let Some(max_ext_drop) = policy.max_external_drop_pp {
        if external_deltas.is_empty() {
            push_missing_check(
                &mut gate_checks,
                "external_metrics_present",
                format!("drop <= {max_ext_drop:.2} pp"),
                "no matched external harness metrics available",
            );
        }
        for ext in &external_deltas {
            let check_name = format!("ext_{}_{}", ext.suite_name, ext.metric_name);
            if ext.metric_name.starts_with("ppl_") {
                let limit = policy.max_ppl_rel_increase.unwrap_or(0.01);
                let threshold = format!("<= +{:.2}%", limit * 100.0);
                let inputs_ok =
                    ext.baseline.is_finite() && ext.baseline > 0.0 && ext.candidate.is_finite();
                if !inputs_ok {
                    gate_checks.push(GateCheckResult {
                        name: check_name,
                        measured: "invalid".to_owned(),
                        threshold,
                        passed: false,
                        detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                    });
                } else {
                    let rel = (ext.candidate / ext.baseline) - 1.0;
                    if !rel.is_finite() {
                        push_non_finite_check(
                            &mut gate_checks,
                            &check_name,
                            threshold,
                            &format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                        );
                    } else {
                        gate_checks.push(GateCheckResult {
                            name: check_name,
                            measured: format!("{:+.3}%", rel * 100.0),
                            threshold,
                            passed: rel <= limit,
                            detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                        });
                    }
                }
            } else {
                let threshold = format!("drop <= {max_ext_drop:.2} pp");
                if !ext.delta_pp.is_finite() {
                    push_non_finite_check(
                        &mut gate_checks,
                        &check_name,
                        threshold,
                        &format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                    );
                } else {
                    let drop = (-ext.delta_pp).max(0.0);
                    gate_checks.push(GateCheckResult {
                        name: check_name,
                        measured: format!("{:+.2} pp", ext.delta_pp),
                        threshold,
                        passed: drop <= max_ext_drop,
                        detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                    });
                }
            }
        }
    }

    let layer_delta = match (&baseline.layers, &candidate.layers) {
        (Some(b), Some(c)) => Some(compare_layer_suites(b, c)),
        _ => None,
    };
    push_checked_metric(
        &mut gate_checks,
        "layer_worst_rel_l2",
        candidate.layers.as_ref().and_then(|l| l.worst_layer_rel_l2),
        policy.max_layer_rel_l2,
        GateCmp::Le,
        |v| format!("{v:.5}"),
        |t| format!("<= {t:.5}"),
        |_| {
            format!(
                "worst relative L2 drift across {} captured layers",
                candidate.layers.as_ref().map_or(0, |l| l.layer_drift.len())
            )
        },
        "layer relative L2 drift metric missing",
    );
    push_checked_metric(
        &mut gate_checks,
        "layer_min_sqnr_db",
        candidate.layers.as_ref().and_then(|l| l.min_layer_sqnr_db),
        policy.min_layer_sqnr_db,
        GateCmp::Ge,
        |v| format!("{v:.2} dB"),
        |t| format!(">= {t:.2} dB"),
        |_| {
            format!(
                "minimum layer SQNR across {} captured layers",
                candidate.layers.as_ref().map_or(0, |l| l.layer_drift.len())
            )
        },
        "layer minimum SQNR metric missing",
    );

    let reasoning_delta = merge_reasoning_comparisons(
        quant_delta
            .as_ref()
            .and_then(|qd| qd.greedy_agreement.as_ref())
            .and_then(|ga| ga.reasoning_comparison.as_ref()),
        behavioral_delta
            .as_ref()
            .and_then(|bd| bd.reasoning_comparison.as_ref()),
    );

    let passed = provenance_ok && gate_checks.iter().all(|g| g.passed);
    let remediations = diagnose_remediations(
        baseline,
        candidate,
        quant_delta.as_ref(),
        behavioral_delta.as_ref(),
        reasoning_delta.as_ref(),
    );

    ComparisonReport {
        policy_name: policy.name.clone(),
        baseline_label: baseline.label.clone(),
        baseline_run_id: baseline.run_id.clone(),
        candidate_label: candidate.label.clone(),
        candidate_run_id: candidate.run_id.clone(),
        provenance_ok,
        provenance_issues,
        perf_delta,
        quant_delta,
        behavioral_delta,
        reasoning_delta,
        layer_delta,
        external_deltas,
        gate_checks,
        remediations,
        passed,
    }
}

fn merge_reasoning_comparisons(
    greedy: Option<&ReasoningLengthComparison>,
    behavioral: Option<&ReasoningLengthComparison>,
) -> Option<ReasoningLengthComparison> {
    match (greedy, behavioral) {
        (None, None) => None,
        (Some(g), None) => Some(g.clone()),
        (None, Some(b)) => Some(b.clone()),
        (Some(g), Some(b)) => {
            let mut per_prompt = g.per_prompt.clone();
            per_prompt.extend(b.per_prompt.clone());
            let total_n = g.n_reasoning_prompts + b.n_reasoning_prompts;
            let base_sum = g.baseline_mean_think_tokens * g.n_reasoning_prompts as f64
                + b.baseline_mean_think_tokens * b.n_reasoning_prompts as f64;
            let cand_sum = g.candidate_mean_think_tokens * g.n_reasoning_prompts as f64
                + b.candidate_mean_think_tokens * b.n_reasoning_prompts as f64;
            let preserved_pairs: Vec<bool> = per_prompt
                .values()
                .filter_map(|m| m.answer_preserved)
                .collect();
            let answer_preserved_rate = if !preserved_pairs.is_empty() {
                let ok = preserved_pairs.iter().filter(|&&v| v).count();
                Some(finite_or_zero(ok as f64 / preserved_pairs.len() as f64))
            } else {
                None
            };
            Some(ReasoningLengthComparison {
                n_reasoning_prompts: total_n,
                baseline_mean_think_tokens: finite_or_zero(base_sum / total_n.max(1) as f64),
                candidate_mean_think_tokens: finite_or_zero(cand_sum / total_n.max(1) as f64),
                think_length_ratio_vs_baseline: (base_sum > 0.0)
                    .then(|| finite_or_zero(cand_sum / base_sum)),
                baseline_unterminated_count: g.baseline_unterminated_count
                    + b.baseline_unterminated_count,
                candidate_unterminated_count: g.candidate_unterminated_count
                    + b.candidate_unterminated_count,
                answer_preserved_rate,
                per_prompt,
            })
        }
    }
}

fn diagnose_remediations(
    baseline: &BenchmarkRun,
    candidate: &BenchmarkRun,
    quant_delta: Option<&QuantDelta>,
    behavioral_delta: Option<&BehavioralComparison>,
    reasoning_delta: Option<&ReasoningLengthComparison>,
) -> Vec<RemediationAdvice> {
    let mut out = Vec::new();
    if let Some(qd) = quant_delta {
        if let Some((dom, worst_rel)) = &qd.worst_domain_ppl_rel
            && *worst_rel > 0.02
            && qd.ppl_rel_increase <= 0.015
        {
            out.push(RemediationAdvice {
                symptom: format!(
                    "Domain perplexity ({dom}) spiked {:+.2}% while overall PPL stayed within {:+.2}%",
                    worst_rel * 100.0,
                    qd.ppl_rel_increase * 100.0
                ),
                root_cause: "Calibration corpus lacked domain jargon, code syntax, or tool schemas."
                    .to_owned(),
                targeted_fix:
                    "Recalibrate imatrix with 256-512 domain-stratified 2,048-token sequences."
                        .to_owned(),
            });
        }
        if qd.ppl_rel_increase > 0.015 || qd.kld_mean.is_some_and(|k| k > 0.05) {
            out.push(RemediationAdvice {
                symptom: format!(
                    "Overall fidelity regressed (PPL {:+.2}%, KLD_mean={:.4})",
                    qd.ppl_rel_increase * 100.0,
                    qd.kld_mean.unwrap_or(0.0)
                ),
                root_cause:
                    "Heavy-tailed or overtrained (high D/N) weight geometry resists low-bit rounding."
                        .to_owned(),
                targeted_fix:
                    "Promote model to Q8_0 / F8_E4M3, or use a smaller 8-bit model for reasoning/code."
                        .to_owned(),
            });
        }
        if let Some(kld99) = qd.kld_p99 {
            let tail_ratio_spike = qd
                .kld_mean
                .is_some_and(|km| km > 0.0 && (kld99 / km) > 12.0 && kld99 > 0.15);
            if kld99 > 0.30 || tail_ratio_spike {
                out.push(RemediationAdvice {
                    symptom: format!("Tail KLD_99 spiked to {kld99:.4}"),
                    root_cause:
                        "Random or short calibration chunks corrupted attention and rare-token tails."
                            .to_owned(),
                    targeted_fix:
                        "Rebuild imatrix with >= 2,048-4,096-token contiguous multi-domain + code sequences and protect lm_head (Q8_0)."
                            .to_owned(),
                });
            }
        }
        if let Some(kld_max) = qd.kld_max
            && kld_max > 3.0
        {
            out.push(RemediationAdvice {
                symptom: format!("Single-token Max-KLD spiked to {kld_max:.4}"),
                root_cause:
                    "Unprotected super-weight channels in ffn_down, attn_output, or ssm_out caused catastrophic single-token logit drift."
                        .to_owned(),
                targeted_fix:
                    "Use --recipe dynamic-hq --auto-calibrate to detect super-weights and promote high-Max-KLD layers to DQ6/Q8_0."
                        .to_owned(),
            });
        }
    }
    if let Some(rd) = reasoning_delta {
        let ratio_out_of_band = rd
            .think_length_ratio_vs_baseline
            .is_some_and(|r| !(0.5..=1.8).contains(&r));
        if rd.candidate_unterminated_count > rd.baseline_unterminated_count || ratio_out_of_band {
            out.push(RemediationAdvice {
                symptom: format!(
                    "Reasoning chain drift detected (think ratio={:.2}x, unterminated {} -> {})",
                    rd.think_length_ratio_vs_baseline.unwrap_or(1.0),
                    rd.baseline_unterminated_count,
                    rd.candidate_unterminated_count
                ),
                root_cause:
                    "Quantization noise disrupted <think>...</think> termination and multi-step reasoning stability."
                        .to_owned(),
                targeted_fix:
                    "Calibrate with reasoning_think traces (--recipe dynamic-hq --auto-calibrate) and raise attn_output/ffn_down precision."
                        .to_owned(),
            });
        }
    }
    if let Some(bd) = behavioral_delta {
        for cat in ["json_schema", "tool_call"] {
            if let Some(mc) = bd.per_category.get(cat)
                && (-mc.net_delta_pp) > 1.0
            {
                out.push(RemediationAdvice {
                    symptom: format!(
                        "Structured output ({cat}) accuracy dropped by {:.2} pp",
                        -mc.net_delta_pp
                    ),
                    root_cause:
                        "Coarse block scaling clipped weight outliers in attention/MLP layers."
                            .to_owned(),
                    targeted_fix:
                        "Tighten group granularity (g=32/g=64) or promote attn_v, attn_output, and ffn_down to Q8_0 / DQ4."
                            .to_owned(),
                });
            }
        }
        if let Some(ruler_m) = bd.per_category.get("ruler")
            && (-ruler_m.net_delta_pp) > 2.0
        {
            let kv_changed = match (
                &baseline.provenance.kv_dtype,
                &candidate.provenance.kv_dtype,
            ) {
                (Some(bk), Some(ck)) => !kv_dtype_eq(bk, ck),
                (None, None) => false,
                _ => true,
            };
            let cand_kv = candidate.provenance.kv_dtype.as_deref().unwrap_or("");
            if kv_changed
                || matches!(
                    dubu_kv::kv::KvDType::parse(cand_kv),
                    Ok(dubu_kv::kv::KvDType::Q4
                        | dubu_kv::kv::KvDType::K4V3
                        | dubu_kv::kv::KvDType::K4V2)
                )
            {
                out.push(RemediationAdvice {
                    symptom: format!(
                        "Long-context RULER accuracy dropped by {:.2} pp (kv={cand_kv})",
                        -ruler_m.net_delta_pp
                    ),
                    root_cause:
                        "Low-bit KV cache quantization or un-rotated K/V outliers degraded long-range retrieval."
                            .to_owned(),
                    targeted_fix:
                        "Promote KV cache to Q8 (or use KV token eviction if static weights < ~4.2 GiB)."
                            .to_owned(),
                });
            }
        }
    }
    out
}

fn kv_dtype_eq(a: &str, b: &str) -> bool {
    match (
        dubu_kv::kv::KvDType::parse(a),
        dubu_kv::kv::KvDType::parse(b),
    ) {
        (Ok(ka), Ok(kb)) => ka == kb,
        _ => a.eq_ignore_ascii_case(b),
    }
}

fn check_provenance(
    base: &BenchmarkRun,
    cand: &BenchmarkRun,
    allow_kv: bool,
    allow_engine: bool,
    allow_backend: bool,
) -> Vec<String> {
    let mut issues = Vec::new();
    let bp = &base.provenance;
    let cp = &cand.provenance;

    if !bp.corpus_sha256.is_empty()
        && !cp.corpus_sha256.is_empty()
        && bp.corpus_sha256 != cp.corpus_sha256
    {
        issues.push("evaluation corpus SHA-256 maps differ".to_owned());
    }
    if let (Some(bt), Some(ct)) = (&bp.tokenizer_sha256, &cp.tokenizer_sha256)
        && bt != ct
    {
        issues.push(format!("tokenizer SHA-256 differs ({bt} vs {ct})"));
    }
    if let (Some(bct), Some(cct)) = (&bp.chat_template_sha256, &cp.chat_template_sha256)
        && bct != cct
    {
        issues.push("chat_template SHA-256 differs".to_owned());
    }
    if let (Some(bctx), Some(cctx)) = (bp.max_context_len, cp.max_context_len)
        && bctx != cctx
    {
        issues.push(format!("max_context_len differs ({bctx} vs {cctx})"));
    }
    if !allow_kv
        && let (Some(bk), Some(ck)) = (&bp.kv_dtype, &cp.kv_dtype)
        && !kv_dtype_eq(bk, ck)
    {
        issues.push(format!(
            "kv_dtype differs ({bk} vs {ck}); pass --allow-kv-change if intentional"
        ));
    }
    if !allow_engine && bp.engine_kind != cp.engine_kind {
        issues.push(format!(
            "engine_kind differs ({} vs {}); pass --allow-engine-change if intentional",
            bp.engine_kind, cp.engine_kind
        ));
    }
    if !allow_backend && bp.backend != cp.backend {
        issues.push(format!(
            "backend differs ({} vs {}); pass --allow-backend-change if intentional",
            bp.backend, cp.backend
        ));
    }
    if let (Some(bs), Some(cs)) = (&base.scope, &cand.scope)
        && bs.loaded_n_layers != cs.loaded_n_layers
    {
        issues.push(format!(
            "loaded_n_layers differs ({} vs {})",
            bs.loaded_n_layers, cs.loaded_n_layers
        ));
    }
    issues
}

fn compute_perf_delta(base: &BenchmarkRun, cand: &BenchmarkRun) -> Option<PerfDelta> {
    let (Some(bp), Some(cp)) = (&base.perf, &cand.perf) else {
        return None;
    };
    let ratio = |num: f64, den: f64| -> f64 { if den > 0.0 { num / den } else { f64::NAN } };
    let memory_ratio = match (&base.memory, &cand.memory) {
        (Some(bm), Some(cm)) if bm.gpu_weight_bytes > 0 => {
            Some(cm.gpu_weight_bytes as f64 / bm.gpu_weight_bytes as f64)
        }
        _ => None,
    };
    let candidate_min_slo_attainment_pct =
        if cp.cells.is_empty() || cp.cells.iter().any(|c| !c.slo_attainment_pct.is_finite()) {
            f64::NAN
        } else {
            cp.cells
                .iter()
                .map(|c| c.slo_attainment_pct)
                .fold(f64::INFINITY, f64::min)
        };
    Some(PerfDelta {
        decode_speedup: ratio(cp.headline_decode_tok_s, bp.headline_decode_tok_s),
        prefill_speedup: ratio(cp.headline_prefill_tok_s, bp.headline_prefill_tok_s),
        ttft_p50_ratio: ratio(cp.headline_ttft_p50_ms, bp.headline_ttft_p50_ms),
        itl_p95_ratio: ratio(cp.headline_itl_p95_ms, bp.headline_itl_p95_ms),
        goodput_ratio: ratio(cp.headline_goodput_req_s, bp.headline_goodput_req_s),
        memory_ratio,
        candidate_min_slo_attainment_pct,
    })
}

fn compute_quant_delta(base: &BenchmarkRun, cand: &BenchmarkRun) -> Option<QuantDelta> {
    let (Some(bq), Some(cq)) = (&base.quant, &cand.quant) else {
        return None;
    };
    let ppl_rel_increase = if bq.overall_ppl > 0.0 && cq.overall_ppl > 0.0 {
        (cq.overall_ppl / bq.overall_ppl) - 1.0
    } else {
        f64::NAN
    };
    let mut per_domain_ppl_rel = BTreeMap::new();
    let mut worst_domain_ppl_rel: Option<(String, f64)> = None;
    for (dom, cm) in &cq.domains {
        if let Some(bm) = bq.domains.get(dom) {
            let rel = if bm.ppl > 0.0 && cm.ppl > 0.0 {
                (cm.ppl / bm.ppl) - 1.0
            } else {
                f64::NAN
            };
            if rel.is_finite()
                && worst_domain_ppl_rel
                    .as_ref()
                    .is_none_or(|(_, best)| rel > *best)
            {
                worst_domain_ppl_rel = Some((dom.clone(), rel));
            }
            per_domain_ppl_rel.insert(dom.clone(), rel);
        }
    }
    let greedy_agreement =
        compare_greedy_trajectories(&bq.greedy_trajectories, &cq.greedy_trajectories);

    Some(QuantDelta {
        baseline_ppl: bq.overall_ppl,
        candidate_ppl: cq.overall_ppl,
        ppl_rel_increase,
        nll_bootstrap_ci: paired_nll_bootstrap(bq, cq),
        per_domain_ppl_rel,
        worst_domain_ppl_rel,
        kld_mean: cq.overall_ref_cmp.as_ref().map(|r| r.kld_mean),
        kld_p95: cq.overall_ref_cmp.as_ref().map(|r| r.kld_p95),
        kld_p99: cq.overall_ref_cmp.as_ref().map(|r| r.kld_p99),
        kld_max: cq.overall_ref_cmp.as_ref().map(|r| r.kld_max),
        jsd_mean: cq.overall_ref_cmp.as_ref().map(|r| r.jsd_mean),
        top1_flip_rate: cq.overall_ref_cmp.as_ref().map(|r| r.top1_flip_rate),
        greedy_agreement,
    })
}

fn compute_external_deltas(base: &BenchmarkRun, cand: &BenchmarkRun) -> Vec<ExternalMetricDelta> {
    let mut out = Vec::new();
    for ce in &cand.external {
        let Some(be) = base
            .external
            .iter()
            .find(|e| e.suite_name == ce.suite_name && e.kind == ce.kind)
        else {
            continue;
        };
        let mcnemar = if !be.task_outcomes.is_empty() && !ce.task_outcomes.is_empty() {
            let pairs: Vec<(bool, bool)> = ce
                .task_outcomes
                .iter()
                .filter_map(|(k, &c_ok)| be.task_outcomes.get(k).map(|&b_ok| (b_ok, c_ok)))
                .collect();
            (!pairs.is_empty()).then(|| mcnemar_exact(&pairs))
        } else {
            None
        };
        for (metric_name, &c_val) in &ce.headline_metrics {
            if let Some(&b_val) = be.headline_metrics.get(metric_name) {
                let scale = if b_val <= 1.0 && c_val <= 1.0 {
                    100.0
                } else {
                    1.0
                };
                out.push(ExternalMetricDelta {
                    suite_name: ce.suite_name.clone(),
                    metric_name: metric_name.clone(),
                    baseline: b_val,
                    candidate: c_val,
                    delta_pp: (c_val - b_val) * scale,
                    mcnemar: mcnemar.clone(),
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::external::{ExternalHarnessKind, ExternalHarnessResult};
    use crate::bench::quant_metrics::{DomainQuantMetrics, QuantFidelityResult};
    use crate::bench::schema::RunProvenance;

    fn minimal_policy() -> GatePolicy {
        GatePolicy {
            name: "test".to_owned(),
            max_ppl_rel_increase: None,
            max_domain_ppl_rel_increase: None,
            max_kld_mean: None,
            max_kld_p95: None,
            max_kld_p99: None,
            max_kld_max: None,
            max_top1_flip_rate: None,
            min_greedy_exact_match: None,
            max_ruler_drop_pp: None,
            max_behavioral_drop_pp: None,
            max_json_schema_drop_pp: None,
            max_tool_call_drop_pp: None,
            max_degeneracy_rate: None,
            max_external_drop_pp: None,
            min_slo_attainment_pct: None,
            max_layer_rel_l2: None,
            min_layer_sqnr_db: None,
            allow_kv_change: false,
            allow_engine_change: false,
            allow_backend_change: false,
        }
    }

    fn provenance() -> RunProvenance {
        RunProvenance {
            engine_kind: "dubu-engine-native".to_owned(),
            engine_version: "test".to_owned(),
            model_id: "test-model".to_owned(),
            model_path: None,
            model_sha256: None,
            model_file_bytes: Some(1024),
            arch: Some("Llama".to_owned()),
            quant_recipe: None,
            effective_bpw: Some(4.25),
            kv_dtype: Some("Q8".to_owned()),
            max_context_len: Some(4096),
            repack_soa: Some(true),
            tokenizer_sha256: Some("tok".to_owned()),
            vocab_size: Some(64),
            chat_template_sha256: Some("chat".to_owned()),
            backend: "cpu".to_owned(),
            device_name: "test".to_owned(),
            device_fingerprint: None,
            peak_bandwidth_gbs: None,
            dist_mode: "None".to_owned(),
            world_size: 1,
            transport: None,
            corpus_sha256: BTreeMap::new(),
        }
    }

    fn run(label: &str) -> BenchmarkRun {
        BenchmarkRun::new(label, provenance())
    }

    fn quant_result(ppl: f64) -> QuantFidelityResult {
        QuantFidelityResult {
            ref_logits_path: None,
            ref_model_id: None,
            total_tokens_scored: 16,
            overall_ppl: ppl,
            overall_ppl_se: 0.01,
            overall_mean_nll: 1.0,
            overall_nll_se: 0.01,
            overall_entropy_nats: 1.0,
            all_chunk_nlls: Vec::new(),
            overall_ref_cmp: None,
            domains: BTreeMap::new(),
            greedy_trajectories: Vec::new(),
        }
    }

    fn domain_metrics(domain: &str, ppl: f64) -> DomainQuantMetrics {
        DomainQuantMetrics {
            domain: domain.to_owned(),
            corpus_sha256: "hash".to_owned(),
            chunks_scored: 1,
            tokens_scored: 16,
            ppl,
            ppl_se: 0.01,
            mean_nll: 1.0,
            nll_se: 0.01,
            mean_entropy_nats: 1.0,
            chunk_nlls: Vec::new(),
            ref_cmp: None,
        }
    }

    fn external_result(metrics: BTreeMap<String, f64>) -> ExternalHarnessResult {
        ExternalHarnessResult {
            kind: ExternalHarnessKind::LmEval,
            source_path: "test.json".to_owned(),
            source_sha256: "sha".to_owned(),
            suite_name: "lm-eval".to_owned(),
            headline_metrics: metrics,
            task_outcomes: BTreeMap::new(),
        }
    }

    fn check<'a>(report: &'a ComparisonReport, name: &str) -> &'a GateCheckResult {
        report
            .gate_checks
            .iter()
            .find(|g| g.name == name)
            .unwrap_or_else(|| panic!("missing gate check {name}: {:?}", report.gate_checks))
    }

    #[test]
    fn non_finite_metrics_fail_closed() {
        let baseline = run("base");
        let mut candidate = run("cand");

        for bad_ppl in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut b = baseline.clone();
            b.quant = Some(quant_result(5.0));
            candidate.quant = Some(quant_result(bad_ppl));
            let mut policy = minimal_policy();
            policy.max_ppl_rel_increase = Some(0.01);
            let report = compare_runs(&b, &candidate, &policy, &ProvenanceCheckOptions::default());
            assert!(!report.passed, "bad_ppl={bad_ppl} must fail");
            let c = check(&report, "quant_ppl_rel_increase");
            assert!(!c.passed, "bad_ppl={bad_ppl} check must fail: {c:?}");
        }

        let mut b = baseline.clone();
        let mut bq = quant_result(5.0);
        bq.domains
            .insert("prose".to_owned(), domain_metrics("prose", 5.0));
        b.quant = Some(bq);
        let mut cq = quant_result(5.0);
        cq.domains
            .insert("prose".to_owned(), domain_metrics("prose", f64::NAN));
        candidate.quant = Some(cq);
        let mut policy = minimal_policy();
        policy.max_domain_ppl_rel_increase = Some(0.02);
        let report = compare_runs(&b, &candidate, &policy, &ProvenanceCheckOptions::default());
        assert!(!report.passed);
        let c = check(&report, "quant_domain_ppl_rel_increase");
        assert!(!c.passed, "non-finite domain PPL must fail: {c:?}");

        let mut b = baseline.clone();
        b.external = vec![external_result(BTreeMap::from([("acc".to_owned(), 0.5)]))];
        candidate.external = vec![external_result(BTreeMap::from([(
            "acc".to_owned(),
            f64::NAN,
        )]))];
        let mut policy = minimal_policy();
        policy.max_external_drop_pp = Some(0.5);
        let report = compare_runs(&b, &candidate, &policy, &ProvenanceCheckOptions::default());
        assert!(!report.passed);
        let c = check(&report, "ext_lm-eval_acc");
        assert!(!c.passed, "non-finite external delta must fail: {c:?}");
    }

    #[test]
    fn missing_metrics_fail_instead_of_passing_vacuously() {
        let baseline = run("base");
        let candidate = run("cand");
        let mut policy = minimal_policy();
        policy.max_ppl_rel_increase = Some(0.01);
        let report = compare_runs(
            &baseline,
            &candidate,
            &policy,
            &ProvenanceCheckOptions::default(),
        );
        assert!(!report.passed);
        let c = check(&report, "quant_ppl_rel_increase");
        assert!(!c.passed);
        assert_eq!(c.measured, "missing");

        let mut b = baseline.clone();
        b.quant = Some(quant_result(5.0));
        let mut c = candidate.clone();
        c.quant = Some(quant_result(0.0));
        let report = compare_runs(&b, &c, &policy, &ProvenanceCheckOptions::default());
        assert!(!report.passed);
        let chk = check(&report, "quant_ppl_rel_increase");
        assert!(!chk.passed, "zero candidate PPL must fail: {chk:?}");

        let no_thresholds = minimal_policy();
        let report = compare_runs(
            &baseline,
            &candidate,
            &no_thresholds,
            &ProvenanceCheckOptions::default(),
        );
        assert!(
            report.passed,
            "no configured thresholds should pass: {report:?}"
        );
    }

    #[test]
    fn absent_threshold_metrics_emit_failing_checks() {
        let baseline = run("base");
        let mut candidate = run("cand");
        candidate.quant = Some(quant_result(5.01));

        let mut policy = minimal_policy();
        policy.max_kld_mean = Some(0.01);
        policy.min_slo_attainment_pct = Some(95.0);
        policy.max_external_drop_pp = Some(0.5);
        policy.max_layer_rel_l2 = Some(0.05);
        let report = compare_runs(
            &baseline,
            &candidate,
            &policy,
            &ProvenanceCheckOptions::default(),
        );
        assert!(!report.passed);
        for name in [
            "quant_kld_mean",
            "perf_slo_attainment",
            "external_metrics_present",
            "layer_worst_rel_l2",
        ] {
            let c = check(&report, name);
            assert!(!c.passed, "{name} should fail when metric is absent: {c:?}");
        }
    }
}
