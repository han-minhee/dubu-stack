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
    if let (Some(pd), Some(min_slo)) = (&perf_delta, policy.min_slo_attainment_pct) {
        let ok = pd.candidate_min_slo_attainment_pct >= min_slo;
        gate_checks.push(GateCheckResult {
            name: "perf_slo_attainment".to_owned(),
            measured: format!("{:.2}%", pd.candidate_min_slo_attainment_pct),
            threshold: format!(">= {:.2}%", min_slo),
            passed: ok,
            detail: "minimum SLO attainment across candidate performance cells".to_owned(),
        });
    }

    let quant_delta = compute_quant_delta(baseline, candidate);
    if let Some(qd) = &quant_delta {
        if let Some(max_ppl) = policy.max_ppl_rel_increase
            && qd.baseline_ppl > 0.0
            && qd.candidate_ppl > 0.0
        {
            let ok = qd.ppl_rel_increase <= max_ppl;
            gate_checks.push(GateCheckResult {
                name: "quant_ppl_rel_increase".to_owned(),
                measured: format!("{:+.3}%", qd.ppl_rel_increase * 100.0),
                threshold: format!("<= +{:.2}%", max_ppl * 100.0),
                passed: ok,
                detail: format!(
                    "overall PPL {:.4} -> {:.4}",
                    qd.baseline_ppl, qd.candidate_ppl
                ),
            });
        }
        if let (Some((dom, worst_rel)), Some(max_dom_ppl)) =
            (&qd.worst_domain_ppl_rel, policy.max_domain_ppl_rel_increase)
        {
            gate_checks.push(GateCheckResult {
                name: "quant_domain_ppl_rel_increase".to_owned(),
                measured: format!("{dom}: {:+.3}%", worst_rel * 100.0),
                threshold: format!("<= +{:.2}%", max_dom_ppl * 100.0),
                passed: *worst_rel <= max_dom_ppl,
                detail: "worst single-domain relative PPL increase".to_owned(),
            });
        }
        if let (Some(kld), Some(max_kld)) = (qd.kld_mean, policy.max_kld_mean) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_mean".to_owned(),
                measured: format!("{kld:.6}"),
                threshold: format!("<= {max_kld:.6}"),
                passed: kld <= max_kld,
                detail: "mean forward KL divergence vs reference logits".to_owned(),
            });
        }
        if let (Some(kld95), Some(max_kld95)) = (qd.kld_p95, policy.max_kld_p95) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_p95".to_owned(),
                measured: format!("{kld95:.6}"),
                threshold: format!("<= {max_kld95:.6}"),
                passed: kld95 <= max_kld95,
                detail: "95th percentile tail KL divergence".to_owned(),
            });
        }
        if let (Some(kld99), Some(max_kld99)) = (qd.kld_p99, policy.max_kld_p99) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_p99".to_owned(),
                measured: format!("{kld99:.6}"),
                threshold: format!("<= {max_kld99:.6}"),
                passed: kld99 <= max_kld99,
                detail: "99th percentile tail KL divergence".to_owned(),
            });
        }
        if let (Some(kld_max), Some(max_kld_max)) = (qd.kld_max, policy.max_kld_max) {
            gate_checks.push(GateCheckResult {
                name: "quant_kld_max".to_owned(),
                measured: format!("{kld_max:.6}"),
                threshold: format!("<= {max_kld_max:.6}"),
                passed: kld_max <= max_kld_max,
                detail: "maximum single-token forward KL divergence outlier".to_owned(),
            });
        }
        if let (Some(flip), Some(max_flip)) = (qd.top1_flip_rate, policy.max_top1_flip_rate) {
            gate_checks.push(GateCheckResult {
                name: "quant_top1_flip_rate".to_owned(),
                measured: format!("{:.2}%", flip * 100.0),
                threshold: format!("<= {:.2}%", max_flip * 100.0),
                passed: flip <= max_flip,
                detail: "fraction of tokens whose argmax decision flipped".to_owned(),
            });
        }
        if let (Some(ga), Some(min_exact)) = (&qd.greedy_agreement, policy.min_greedy_exact_match) {
            gate_checks.push(GateCheckResult {
                name: "quant_greedy_exact_match".to_owned(),
                measured: format!("{:.2}%", ga.exact_match_rate * 100.0),
                threshold: format!(">= {:.2}%", min_exact * 100.0),
                passed: ga.exact_match_rate >= min_exact,
                detail: format!(
                    "mean prefix {:.1} tok, token agreement {:.1}%",
                    ga.mean_prefix_match_tokens,
                    ga.token_level_agreement * 100.0
                ),
            });
        }
    }

    let behavioral_delta = match (&baseline.behavioral, &candidate.behavioral) {
        (Some(b), Some(c)) => {
            let cmp = compare_behavioral(b, c);
            if let Some(max_drop) = policy.max_behavioral_drop_pp {
                let drop = (-cmp.overall.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_overall_drop".to_owned(),
                    measured: format!("{:+.2} pp", cmp.overall.net_delta_pp),
                    threshold: format!("drop <= {max_drop:.2} pp"),
                    passed: drop <= max_drop,
                    detail: format!(
                        "McNemar p={:.4}, pass->fail={}, fail->pass={}",
                        cmp.overall.exact_p_value,
                        cmp.overall.pass_to_fail,
                        cmp.overall.fail_to_pass
                    ),
                });
            }
            if let (Some(ruler_m), Some(max_r_drop)) =
                (cmp.per_category.get("ruler"), policy.max_ruler_drop_pp)
            {
                let drop = (-ruler_m.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_ruler_drop".to_owned(),
                    measured: format!("{:+.2} pp", ruler_m.net_delta_pp),
                    threshold: format!("drop <= {max_r_drop:.2} pp"),
                    passed: drop <= max_r_drop,
                    detail: format!(
                        "RULER long-context flip rate {:.2}%",
                        ruler_m.flip_rate * 100.0
                    ),
                });
            }
            if let (Some(json_m), Some(max_j_drop)) = (
                cmp.per_category.get("json_schema"),
                policy.max_json_schema_drop_pp,
            ) {
                let drop = (-json_m.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_json_schema_drop".to_owned(),
                    measured: format!("{:+.2} pp", json_m.net_delta_pp),
                    threshold: format!("drop <= {max_j_drop:.2} pp"),
                    passed: drop <= max_j_drop,
                    detail: "strict raw JSON schema adherence".to_owned(),
                });
            }
            if let (Some(tool_m), Some(max_t_drop)) = (
                cmp.per_category.get("tool_call"),
                policy.max_tool_call_drop_pp,
            ) {
                let drop = (-tool_m.net_delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: "behavioral_tool_call_drop".to_owned(),
                    measured: format!("{:+.2} pp", tool_m.net_delta_pp),
                    threshold: format!("drop <= {max_t_drop:.2} pp"),
                    passed: drop <= max_t_drop,
                    detail: "strict function/tool-call payload adherence".to_owned(),
                });
            }
            if let Some(max_degen) = policy.max_degeneracy_rate {
                gate_checks.push(GateCheckResult {
                    name: "behavioral_degeneracy_rate".to_owned(),
                    measured: format!("{:.2}%", c.degeneracy_rate * 100.0),
                    threshold: format!("<= {:.2}%", max_degen * 100.0),
                    passed: c.degeneracy_rate <= max_degen,
                    detail: format!(
                        "{}/{} candidate behavioral outputs flagged degenerate",
                        c.degeneracy_count, c.total_tasks
                    ),
                });
            }
            Some(cmp)
        }
        _ => None,
    };

    let external_deltas = compute_external_deltas(baseline, candidate);
    if let Some(max_ext_drop) = policy.max_external_drop_pp {
        for ext in &external_deltas {
            if ext.metric_name.starts_with("ppl_") {
                if ext.baseline > 0.0 {
                    let rel = (ext.candidate / ext.baseline) - 1.0;
                    let limit = policy.max_ppl_rel_increase.unwrap_or(0.01);
                    gate_checks.push(GateCheckResult {
                        name: format!("ext_{}_{}", ext.suite_name, ext.metric_name),
                        measured: format!("{:+.3}%", rel * 100.0),
                        threshold: format!("<= +{:.2}%", limit * 100.0),
                        passed: rel <= limit,
                        detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                    });
                }
            } else {
                let drop = (-ext.delta_pp).max(0.0);
                gate_checks.push(GateCheckResult {
                    name: format!("ext_{}_{}", ext.suite_name, ext.metric_name),
                    measured: format!("{:+.2} pp", ext.delta_pp),
                    threshold: format!("drop <= {max_ext_drop:.2} pp"),
                    passed: drop <= max_ext_drop,
                    detail: format!("{:.4} -> {:.4}", ext.baseline, ext.candidate),
                });
            }
        }
    }

    let layer_delta = match (&baseline.layers, &candidate.layers) {
        (Some(b), Some(c)) => Some(compare_layer_suites(b, c)),
        _ => None,
    };
    if let Some(ref c_layers) = candidate.layers {
        if let (Some(worst), Some(max_rel)) = (c_layers.worst_layer_rel_l2, policy.max_layer_rel_l2)
        {
            gate_checks.push(GateCheckResult {
                name: "layer_worst_rel_l2".to_owned(),
                measured: format!("{worst:.5}"),
                threshold: format!("<= {max_rel:.5}"),
                passed: worst <= max_rel,
                detail: format!(
                    "worst relative L2 drift across {} captured layers",
                    c_layers.layer_drift.len()
                ),
            });
        }
        if let (Some(min_sqnr), Some(req_sqnr)) =
            (c_layers.min_layer_sqnr_db, policy.min_layer_sqnr_db)
        {
            gate_checks.push(GateCheckResult {
                name: "layer_min_sqnr_db".to_owned(),
                measured: format!("{min_sqnr:.2} dB"),
                threshold: format!(">= {req_sqnr:.2} dB"),
                passed: min_sqnr >= req_sqnr,
                detail: format!(
                    "minimum layer SQNR across {} captured layers",
                    c_layers.layer_drift.len()
                ),
            });
        }
    }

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
                    crate::kv::KvDType::parse(cand_kv),
                    Ok(crate::kv::KvDType::Q4
                        | crate::kv::KvDType::K4V3
                        | crate::kv::KvDType::K4V2)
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
    match (crate::kv::KvDType::parse(a), crate::kv::KvDType::parse(b)) {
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
    let ratio = |num: f64, den: f64| -> f64 {
        if den > 0.0 && num.is_finite() {
            finite_or_zero(num / den)
        } else {
            1.0
        }
    };
    let memory_ratio = match (&base.memory, &cand.memory) {
        (Some(bm), Some(cm)) if bm.gpu_weight_bytes > 0 => Some(finite_or_zero(
            cm.gpu_weight_bytes as f64 / bm.gpu_weight_bytes as f64,
        )),
        _ => None,
    };
    let candidate_min_slo_attainment_pct = cp
        .cells
        .iter()
        .map(|c| c.slo_attainment_pct)
        .fold(100.0f64, f64::min);
    Some(PerfDelta {
        decode_speedup: ratio(cp.headline_decode_tok_s, bp.headline_decode_tok_s),
        prefill_speedup: ratio(cp.headline_prefill_tok_s, bp.headline_prefill_tok_s),
        ttft_p50_ratio: ratio(cp.headline_ttft_p50_ms, bp.headline_ttft_p50_ms),
        itl_p95_ratio: ratio(cp.headline_itl_p95_ms, bp.headline_itl_p95_ms),
        goodput_ratio: ratio(cp.headline_goodput_req_s, bp.headline_goodput_req_s),
        memory_ratio,
        candidate_min_slo_attainment_pct: finite_or_zero(candidate_min_slo_attainment_pct),
    })
}

fn compute_quant_delta(base: &BenchmarkRun, cand: &BenchmarkRun) -> Option<QuantDelta> {
    let (Some(bq), Some(cq)) = (&base.quant, &cand.quant) else {
        return None;
    };
    let ppl_rel_increase = if bq.overall_ppl > 0.0 && cq.overall_ppl > 0.0 {
        finite_or_zero((cq.overall_ppl / bq.overall_ppl) - 1.0)
    } else {
        0.0
    };
    let mut per_domain_ppl_rel = BTreeMap::new();
    let mut worst_domain_ppl_rel: Option<(String, f64)> = None;
    for (dom, cm) in &cq.domains {
        if let Some(bm) = bq.domains.get(dom)
            && bm.ppl > 0.0
        {
            let rel = finite_or_zero((cm.ppl / bm.ppl) - 1.0);
            if worst_domain_ppl_rel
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
                    delta_pp: finite_or_zero((c_val - b_val) * scale),
                    mcnemar: mcnemar.clone(),
                });
            }
        }
    }
    out
}
