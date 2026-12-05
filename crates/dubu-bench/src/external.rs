use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schema::finite_or_zero;
use crate::stats::{sha256_bytes, sha256_file};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExternalHarnessKind {
    LmEval,
    EvalPlus,
    LiveCodeBench,
    DubuLlm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalHarnessResult {
    pub kind: ExternalHarnessKind,
    pub source_path: String,
    pub source_sha256: String,
    pub suite_name: String,
    pub headline_metrics: BTreeMap<String, f64>,
    pub task_outcomes: BTreeMap<String, bool>,
}

/// Ingest EleutherAI `lm-evaluation-harness` JSON output.
pub fn ingest_lm_eval(path: &Path) -> Result<ExternalHarnessResult> {
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read lm-eval JSON {}", path.display()))?;
    let source_sha256 = sha256_bytes(&raw);
    let val: Value = serde_json::from_slice(&raw)?;
    let results = val
        .get("results")
        .and_then(|v| v.as_object())
        .context("lm-eval JSON missing top-level 'results' object")?;

    const PREFERRED_KEYS: &[&str] = &[
        "acc,none",
        "acc_norm,none",
        "exact_match,strict-match",
        "exact_match,none",
        "prompt_level_strict_acc,none",
        "inst_level_strict_acc,none",
        "pass@1",
        "pass@1,none",
        "acc",
        "exact_match",
    ];

    let mut headline_metrics = BTreeMap::new();
    for (task_name, task_val) in results {
        let Some(obj) = task_val.as_object() else {
            continue;
        };
        let mut chosen = None;
        for &pref in PREFERRED_KEYS {
            if let Some(num) = obj.get(pref).and_then(|v| v.as_f64())
                && num.is_finite()
            {
                chosen = Some(num);
                break;
            }
        }
        if chosen.is_none() {
            for (k, v) in obj {
                if k.contains("stderr") || k == "alias" {
                    continue;
                }
                if let Some(num) = v.as_f64()
                    && num.is_finite()
                {
                    chosen = Some(num);
                    break;
                }
            }
        }
        if let Some(score) = chosen {
            headline_metrics.insert(task_name.clone(), finite_or_zero(score));
        }
    }

    if headline_metrics.is_empty() {
        bail!("no numeric task metrics found in {}", path.display());
    }
    let avg = headline_metrics.values().sum::<f64>() / headline_metrics.len() as f64;
    headline_metrics.insert("lm_eval_mean".to_owned(), finite_or_zero(avg));

    Ok(ExternalHarnessResult {
        kind: ExternalHarnessKind::LmEval,
        source_path: path.display().to_string(),
        source_sha256,
        suite_name: "lm-eval".to_owned(),
        headline_metrics,
        task_outcomes: BTreeMap::new(),
    })
}

/// Ingest EvalPlus (`eval_results.json`) output for HumanEval+ / MBPP+.
pub fn ingest_evalplus(path: &Path) -> Result<ExternalHarnessResult> {
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read EvalPlus JSON {}", path.display()))?;
    let source_sha256 = sha256_bytes(&raw);
    let val: Value = serde_json::from_slice(&raw)?;
    let eval_obj = val
        .get("eval")
        .and_then(|v| v.as_object())
        .context("EvalPlus JSON missing top-level 'eval' object")?;

    let mut total = 0usize;
    let mut base_pass = 0usize;
    let mut plus_pass = 0usize;
    let mut has_plus = false;
    let mut task_outcomes = BTreeMap::new();

    for (task_id, samples_val) in eval_obj {
        let Some(arr) = samples_val.as_array() else {
            continue;
        };
        let Some(first) = arr.first() else {
            continue;
        };
        total += 1;
        let b_ok = first
            .get("base_status")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s == "pass");
        if b_ok {
            base_pass += 1;
        }
        let p_opt = first.get("plus_status").and_then(|v| v.as_str());
        let final_ok = if let Some(ps) = p_opt {
            has_plus = true;
            let ok = ps == "pass";
            if ok {
                plus_pass += 1;
            }
            ok
        } else {
            b_ok
        };
        task_outcomes.insert(task_id.clone(), final_ok);
    }

    if total == 0 {
        bail!(
            "no evaluated tasks found in EvalPlus file {}",
            path.display()
        );
    }

    let mut headline_metrics = BTreeMap::new();
    headline_metrics.insert(
        "base_pass_at_1".to_owned(),
        finite_or_zero(base_pass as f64 / total as f64),
    );
    if has_plus {
        headline_metrics.insert(
            "plus_pass_at_1".to_owned(),
            finite_or_zero(plus_pass as f64 / total as f64),
        );
    }

    Ok(ExternalHarnessResult {
        kind: ExternalHarnessKind::EvalPlus,
        source_path: path.display().to_string(),
        source_sha256,
        suite_name: "evalplus".to_owned(),
        headline_metrics,
        task_outcomes,
    })
}

/// Ingest LiveCodeBench JSON evaluation output.
pub fn ingest_livecodebench(path: &Path) -> Result<ExternalHarnessResult> {
    let raw = std::fs::read(path)
        .with_context(|| format!("failed to read LiveCodeBench JSON {}", path.display()))?;
    let source_sha256 = sha256_bytes(&raw);
    let val: Value = serde_json::from_slice(&raw)?;

    let mut task_outcomes = BTreeMap::new();
    let mut headline_metrics = BTreeMap::new();

    let rows: Option<&Vec<Value>> = val
        .as_array()
        .or_else(|| val.get("results").and_then(|v| v.as_array()))
        .or_else(|| val.get("eval").and_then(|v| v.as_array()));

    if let Some(arr) = rows {
        for (idx, item) in arr.iter().enumerate() {
            let tid = item
                .get("question_id")
                .or_else(|| item.get("task_id"))
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("lcb-{idx}"));
            let passed = item
                .get("passed")
                .and_then(|v| v.as_bool())
                .or_else(|| {
                    item.get("graded_list")
                        .and_then(|v| v.as_array())
                        .and_then(|g| g.first())
                        .and_then(|b| b.as_bool())
                })
                .unwrap_or(false);
            task_outcomes.insert(tid, passed);
        }
    } else if let Some(obj) = val.as_object() {
        if let Some(detail) = obj
            .get("eval")
            .or_else(|| obj.get("results"))
            .and_then(|v| v.as_object())
        {
            for (k, v) in detail {
                if let Some(b) = v.as_bool() {
                    task_outcomes.insert(k.clone(), b);
                } else if let Some(b) = v.get("passed").and_then(|x| x.as_bool()) {
                    task_outcomes.insert(k.clone(), b);
                } else if let Some(num) = v.as_f64() {
                    headline_metrics.insert(k.clone(), finite_or_zero(num));
                }
            }
        }
        for key in ["pass@1", "pass_at_1", "accuracy"] {
            if let Some(num) = obj.get(key).and_then(|v| v.as_f64()) {
                headline_metrics.insert("pass_at_1".to_owned(), finite_or_zero(num));
            }
        }
    }

    if !task_outcomes.is_empty() {
        let passed = task_outcomes.values().filter(|&&b| b).count();
        headline_metrics.insert(
            "pass_at_1".to_owned(),
            finite_or_zero(passed as f64 / task_outcomes.len() as f64),
        );
    }

    if headline_metrics.is_empty() && task_outcomes.is_empty() {
        bail!(
            "unrecognized LiveCodeBench JSON format in {}",
            path.display()
        );
    }

    Ok(ExternalHarnessResult {
        kind: ExternalHarnessKind::LiveCodeBench,
        source_path: path.display().to_string(),
        source_sha256,
        suite_name: "livecodebench".to_owned(),
        headline_metrics,
        task_outcomes,
    })
}

/// Ingest `dubu-llm` qualification artifacts directory (`humaneval.json`, `canaries.json`, `ppl/*.log`).
pub fn ingest_dubu_llm(dir: &Path) -> Result<ExternalHarnessResult> {
    if !dir.is_dir() {
        bail!(
            "dubu-llm artifact path {} is not a directory",
            dir.display()
        );
    }
    let mut headline_metrics = BTreeMap::new();
    let mut task_outcomes = BTreeMap::new();
    let mut digest_parts = Vec::new();

    let humaneval_path = dir.join("humaneval.json");
    if humaneval_path.is_file() {
        digest_parts.push(sha256_file(&humaneval_path)?);
        let val: Value = serde_json::from_slice(&std::fs::read(&humaneval_path)?)?;
        if let Some(rows) = val.get("rows").and_then(|v| v.as_array()) {
            let mut pass = 0usize;
            for r in rows {
                if let (Some(tid), Some(ok)) = (
                    r.get("task_id").and_then(|v| v.as_str()),
                    r.get("passed").and_then(|v| v.as_bool()),
                ) {
                    if ok {
                        pass += 1;
                    }
                    task_outcomes.insert(format!("humaneval::{tid}"), ok);
                }
            }
            if !rows.is_empty() {
                headline_metrics.insert(
                    "humaneval_pass_at_1".to_owned(),
                    finite_or_zero(pass as f64 / rows.len() as f64),
                );
            }
        }
    }

    let canaries_path = dir.join("canaries.json");
    if canaries_path.is_file() {
        digest_parts.push(sha256_file(&canaries_path)?);
        let val: Value = serde_json::from_slice(&std::fs::read(&canaries_path)?)?;
        if let Some(rows) = val.get("rows").and_then(|v| v.as_array()) {
            let mut total = 0usize;
            let mut pass = 0usize;
            for (b_idx, batch) in rows.iter().enumerate() {
                let kind = batch
                    .get("workload")
                    .and_then(|w| w.get("prompt"))
                    .and_then(|p| p.as_str())
                    .unwrap_or("canary");
                if let Some(reqs) = batch.get("requests").and_then(|r| r.as_array()) {
                    for (r_idx, req) in reqs.iter().enumerate() {
                        if let Some(ok) = req.get("correct").and_then(|v| v.as_bool()) {
                            total += 1;
                            if ok {
                                pass += 1;
                            }
                            task_outcomes.insert(format!("canary::{kind}-{b_idx}-{r_idx}"), ok);
                        }
                    }
                }
            }
            if total > 0 {
                headline_metrics.insert(
                    "canary_pass_rate".to_owned(),
                    finite_or_zero(pass as f64 / total as f64),
                );
            }
        }
    }

    let ppl_dir = dir.join("ppl");
    if ppl_dir.is_dir() {
        let re = Regex::new(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)")?;
        for entry in std::fs::read_dir(&ppl_dir)? {
            let path = entry?.path();
            if path.is_file()
                && let Some(fname) = path.file_name().and_then(|s| s.to_str())
                && fname.ends_with(".log")
            {
                let text = std::fs::read_to_string(&path)?;
                if let Some(caps) = re.captures(&text)
                    && let Ok(ppl) = caps[1].parse::<f64>()
                {
                    let stem = fname.trim_end_matches(".log");
                    headline_metrics.insert(format!("ppl_{stem}"), finite_or_zero(ppl));
                    digest_parts.push(sha256_bytes(text.as_bytes()));
                }
            }
        }
    }

    if headline_metrics.is_empty() {
        bail!(
            "no recognized dubu-llm artifacts found under {}",
            dir.display()
        );
    }
    digest_parts.sort();
    let combined = sha256_bytes(digest_parts.join(":").as_bytes());

    Ok(ExternalHarnessResult {
        kind: ExternalHarnessKind::DubuLlm,
        source_path: dir.display().to_string(),
        source_sha256: combined,
        suite_name: "dubu-llm".to_owned(),
        headline_metrics,
        task_outcomes,
    })
}
