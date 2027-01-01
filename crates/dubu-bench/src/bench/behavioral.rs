use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;
use dubu_tokenizer::tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench::schema::{SloConfig, finite_or_zero};
use crate::bench::stats::{McNemarResult, SplitMix64, mcnemar_exact};
use crate::bench::target::{GenRequest, Target};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DegeneracyReport {
    pub is_empty: bool,
    pub repeated_4gram_ratio: f64,
    pub max_char_run: usize,
    pub hit_max_tokens_without_stop: bool,
    pub is_degenerate: bool,
}

/// Detect empty generations, repeated 4-gram loops (word or char-window), and character runs.
pub fn analyze_degeneracy(text: &str, hit_max_tokens_without_stop: bool) -> DegeneracyReport {
    let trimmed = text.trim();
    let is_empty = trimmed.is_empty();

    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let word_rep_ratio = if words.len() >= 8 {
        let mut seen = HashSet::new();
        let total = words.len() - 3;
        let mut dup = 0usize;
        for win in words.windows(4) {
            if !seen.insert(win) {
                dup += 1;
            }
        }
        dup as f64 / total as f64
    } else {
        0.0
    };

    let chars: Vec<char> = trimmed.chars().collect();
    let char_rep_ratio = if chars.len() >= 48 {
        let mut seen = HashSet::new();
        let total = chars.len() - 15;
        let mut dup = 0usize;
        for win in chars.windows(16) {
            if !seen.insert(win) {
                dup += 1;
            }
        }
        dup as f64 / total as f64
    } else {
        0.0
    };

    let repeated_4gram_ratio = word_rep_ratio.max(char_rep_ratio);

    let mut max_char_run = 0usize;
    let mut cur_run = 0usize;
    let mut prev: Option<char> = None;
    for ch in trimmed.chars() {
        if Some(ch) == prev {
            cur_run += 1;
        } else {
            cur_run = 1;
            prev = Some(ch);
        }
        max_char_run = max_char_run.max(cur_run);
    }

    let is_degenerate = is_empty || repeated_4gram_ratio > 0.35 || max_char_run >= 24;
    DegeneracyReport {
        is_empty,
        repeated_4gram_ratio: finite_or_zero(repeated_4gram_ratio),
        max_char_run,
        hit_max_tokens_without_stop,
        is_degenerate,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulerConfig {
    pub lengths: Vec<usize>,
    pub depths_pct: Vec<usize>,
    pub seed: u64,
    pub enabled: bool,
}

impl Default for RulerConfig {
    fn default() -> Self {
        Self {
            lengths: vec![512, 2048, 8192],
            depths_pct: vec![10, 50, 90],
            seed: 2026,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReasoningLengthMetrics {
    pub think_tokens: usize,
    pub answer_tokens: usize,
    pub unterminated_think: bool,
    #[serde(default)]
    pub think_length_ratio_vs_baseline: Option<f64>,
    #[serde(default)]
    pub answer_preserved: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReasoningLengthComparison {
    pub n_reasoning_prompts: usize,
    pub baseline_mean_think_tokens: f64,
    pub candidate_mean_think_tokens: f64,
    pub think_length_ratio_vs_baseline: Option<f64>,
    pub baseline_unterminated_count: usize,
    pub candidate_unterminated_count: usize,
    pub answer_preserved_rate: Option<f64>,
    #[serde(default)]
    pub per_prompt: BTreeMap<String, ReasoningLengthMetrics>,
}

fn estimate_span_tokens(span: &str) -> usize {
    let trimmed = span.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let words = trimmed.split_whitespace().count();
    let non_ascii = trimmed.chars().filter(|c| !c.is_ascii()).count();
    let punct = trimmed.chars().filter(|c| c.is_ascii_punctuation()).count();
    words.max(1) + (non_ascii / 2) + (punct / 4)
}

const REASONING_TAG_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<think:opensource>", "</think:opensource>"),
    ("[think]", "[/think]"),
    ("<ernie:think>", "</ernie:think>"),
    ("<mm:think>", "</mm:think>"),
];

fn split_reasoning_block(text: &str) -> (&str, &str, bool) {
    let lower = text.to_ascii_lowercase();
    for &(open, close) in REASONING_TAG_PAIRS {
        if let Some(open_pos) = lower.find(open) {
            let after_open = open_pos + open.len();
            return if let Some(rel_close) = lower[after_open..].rfind(close) {
                let close_start = after_open + rel_close;
                let close_end = close_start + close.len();
                (
                    text[after_open..close_start].trim(),
                    text[close_end..].trim(),
                    false,
                )
            } else {
                (text[after_open..].trim(), "", true)
            };
        }
    }
    for &(_open, close) in REASONING_TAG_PAIRS {
        if let Some(close_pos) = lower.rfind(close) {
            return (
                text[..close_pos].trim(),
                text[close_pos + close.len()..].trim(),
                false,
            );
        }
    }
    ("", text.trim(), false)
}

/// Extract the final answer segment after the last reasoning closing tag, including outputs
/// that only carry the closing tag (empty string if a reasoning block is unterminated).
pub fn extract_final_answer(text: &str) -> &str {
    split_reasoning_block(text).1
}

/// Analyze reasoning-block token length, termination, and answer length.
pub fn analyze_reasoning_length(text: &str, token_ids: Option<&[u32]>) -> ReasoningLengthMetrics {
    let (think_span, answer_span, unterminated_think) = split_reasoning_block(text);

    let est_think = estimate_span_tokens(think_span);
    let est_answer = estimate_span_tokens(answer_span);
    let (think_tokens, answer_tokens) = match token_ids {
        Some(ids) if !ids.is_empty() => {
            let total = ids.len();
            if think_span.is_empty() && !unterminated_think {
                (0, total)
            } else if answer_span.is_empty() {
                (total, 0)
            } else {
                let est_sum = (est_think + est_answer).max(1);
                let t = ((total * est_think) / est_sum).clamp(1, total.saturating_sub(1).max(1));
                (t, total.saturating_sub(t))
            }
        }
        _ => (est_think, est_answer),
    };

    ReasoningLengthMetrics {
        think_tokens,
        answer_tokens,
        unterminated_think,
        think_length_ratio_vs_baseline: None,
        answer_preserved: None,
    }
}

fn normalize_answer_for_match(ans: &str) -> String {
    ans.trim()
        .trim_end_matches('.')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Compare paired baseline and candidate `<think>...</think>` outputs across prompts.
pub fn compare_reasoning_items<'a, I>(pairs: I) -> Option<ReasoningLengthComparison>
where
    I: IntoIterator<
        Item = (
            &'a str,
            &'a str,
            &'a ReasoningLengthMetrics,
            &'a str,
            &'a ReasoningLengthMetrics,
        ),
    >,
{
    let mut per_prompt = BTreeMap::new();
    let mut base_think_sum = 0usize;
    let mut cand_think_sum = 0usize;
    let mut base_unterm = 0usize;
    let mut cand_unterm = 0usize;
    let mut preserved_count = 0usize;
    let mut compared_answers = 0usize;

    for (id, base_text, base_m, cand_text, cand_m) in pairs {
        base_think_sum += base_m.think_tokens;
        cand_think_sum += cand_m.think_tokens;
        if base_m.unterminated_think {
            base_unterm += 1;
        }
        if cand_m.unterminated_think {
            cand_unterm += 1;
        }
        let ratio = if base_m.think_tokens > 0 {
            Some(finite_or_zero(
                cand_m.think_tokens as f64 / base_m.think_tokens as f64,
            ))
        } else {
            None
        };
        let b_ans = normalize_answer_for_match(extract_final_answer(base_text));
        let c_ans = normalize_answer_for_match(extract_final_answer(cand_text));
        let preserved = if !b_ans.is_empty() {
            compared_answers += 1;
            let ok = !cand_m.unterminated_think && b_ans == c_ans;
            if ok {
                preserved_count += 1;
            }
            Some(ok)
        } else {
            None
        };
        let mut entry = cand_m.clone();
        entry.think_length_ratio_vs_baseline = ratio;
        entry.answer_preserved = preserved;
        per_prompt.insert(id.to_owned(), entry);
    }

    let n = per_prompt.len();
    if n == 0 {
        return None;
    }
    let baseline_mean_think_tokens = finite_or_zero(base_think_sum as f64 / n as f64);
    let candidate_mean_think_tokens = finite_or_zero(cand_think_sum as f64 / n as f64);
    let think_length_ratio_vs_baseline = if base_think_sum > 0 {
        Some(finite_or_zero(
            cand_think_sum as f64 / base_think_sum as f64,
        ))
    } else {
        None
    };
    let answer_preserved_rate = if compared_answers > 0 {
        Some(finite_or_zero(
            preserved_count as f64 / compared_answers as f64,
        ))
    } else {
        None
    };

    Some(ReasoningLengthComparison {
        n_reasoning_prompts: n,
        baseline_mean_think_tokens,
        candidate_mean_think_tokens,
        think_length_ratio_vs_baseline,
        baseline_unterminated_count: base_unterm,
        candidate_unterminated_count: cand_unterm,
        answer_preserved_rate,
        per_prompt,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralTaskResult {
    pub task_id: String,
    pub category: String,
    pub sub_kind: String,
    pub context_len: Option<usize>,
    pub depth_pct: Option<usize>,
    pub expected_summary: String,
    pub output_preview: String,
    pub passed: bool,
    pub degeneracy: DegeneracyReport,
    pub latency_ms: f64,
    #[serde(default)]
    pub reasoning: Option<ReasoningLengthMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryScore {
    pub total: usize,
    pub passed: usize,
    pub accuracy_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulerSummary {
    pub overall_score_pct: f64,
    pub by_length_pct: BTreeMap<usize, f64>,
    pub by_depth_pct: BTreeMap<usize, f64>,
    pub by_task_type_pct: BTreeMap<String, f64>,
    pub heatmap: BTreeMap<usize, BTreeMap<usize, f64>>,
    pub skipped_lengths: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralSuiteResult {
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub overall_accuracy_pct: f64,
    pub degeneracy_count: usize,
    pub degeneracy_rate: f64,
    pub categories: BTreeMap<String, CategoryScore>,
    pub ruler: Option<RulerSummary>,
    pub tasks: Vec<BehavioralTaskResult>,
    #[serde(default)]
    pub reasoning_summary: Option<ReasoningLengthMetrics>,
}

enum CanaryVerifier {
    ExactJson {
        expected: Value,
        require_strict_raw: bool,
    },
    ToolCall {
        expected_name: &'static str,
        expected_args: Vec<(&'static str, Value)>,
    },
    BulletCountAndForbidden {
        bullets: usize,
        forbidden: Vec<&'static str>,
    },
    WordRangeAndContains {
        min_words: usize,
        max_words: usize,
        must_contain: Vec<&'static str>,
    },
    PrefixSuffix {
        prefix: &'static str,
        suffix: &'static str,
    },
    AllCapsMinWords {
        min_words: usize,
        must_contain: &'static str,
    },
    KeyValueLines {
        pairs: Vec<(&'static str, &'static str)>,
    },
    ForbiddenAndExactWord {
        forbidden: Vec<&'static str>,
        must_contain_ci: &'static str,
    },
    AnswerContainsCi {
        accepted: Vec<&'static str>,
    },
    ThinkAnswerContainsCi {
        accepted: Vec<&'static str>,
    },
}

struct CanaryTaskSpec {
    id: &'static str,
    category: &'static str,
    sub_kind: &'static str,
    prompt: &'static str,
    max_tokens: usize,
    expected_summary: &'static str,
    verifier: CanaryVerifier,
}

struct RulerTaskSpec {
    id: String,
    sub_kind: String,
    context_len: usize,
    depth_pct: Option<usize>,
    prompt: String,
    expected: String,
}

/// Run Tier-3 chat-templated verifiable behavioral canaries and RULER long-context stress tests.
pub async fn run_behavioral_suite(
    target: &Target<'_>,
    ruler_cfg: &RulerConfig,
    slo: &SloConfig,
) -> Result<BehavioralSuiteResult> {
    let mut tasks = Vec::new();
    let canaries = builtin_canary_specs();
    for spec in &canaries {
        let req = GenRequest {
            messages: Some(vec![ChatMessage {
                role: "user".to_owned(),
                content: spec.prompt.to_owned(),
            }]),
            max_tokens: spec.max_tokens,
            temperature: 0.0,
            seed: 42,
            ..GenRequest::default()
        };
        let resp = target.generate_async(&req, slo).await?;
        let passed = verify_canary(&spec.verifier, &resp.text);
        let degen = analyze_degeneracy(&resp.text, resp.hit_max_tokens);
        let lower = resp.text.to_ascii_lowercase();
        let reasoning = if spec.category.starts_with("reasoning")
            || REASONING_TAG_PAIRS
                .iter()
                .any(|&(o, c)| lower.contains(o) || lower.contains(c))
        {
            Some(analyze_reasoning_length(
                &resp.text,
                resp.token_ids.as_deref(),
            ))
        } else {
            None
        };
        tasks.push(BehavioralTaskResult {
            task_id: spec.id.to_owned(),
            category: spec.category.to_owned(),
            sub_kind: spec.sub_kind.to_owned(),
            context_len: None,
            depth_pct: None,
            expected_summary: spec.expected_summary.to_owned(),
            output_preview: truncate_preview(&resp.text, 160),
            passed,
            degeneracy: degen,
            latency_ms: finite_or_zero(resp.wall_ms),
            reasoning,
        });
    }

    let mut skipped_lengths = Vec::new();
    let mut ran_ruler = false;
    if ruler_cfg.enabled {
        let max_ctx = target.max_context_len();
        let mut active_lengths = Vec::new();
        for &len in &ruler_cfg.lengths {
            if len + 128 <= max_ctx {
                active_lengths.push(len);
            } else {
                skipped_lengths.push(len);
            }
        }
        if !active_lengths.is_empty() {
            ran_ruler = true;
            let mut rng = SplitMix64::new(ruler_cfg.seed);
            let ruler_specs =
                build_ruler_tasks(target, &active_lengths, &ruler_cfg.depths_pct, &mut rng);
            for rspec in ruler_specs {
                let req = GenRequest {
                    messages: Some(vec![ChatMessage {
                        role: "user".to_owned(),
                        content: rspec.prompt,
                    }]),
                    max_tokens: 48,
                    temperature: 0.0,
                    seed: ruler_cfg.seed,
                    ..GenRequest::default()
                };
                let resp = target.generate_async(&req, slo).await?;
                let passed = resp
                    .text
                    .to_ascii_lowercase()
                    .contains(&rspec.expected.to_ascii_lowercase());
                let degen = analyze_degeneracy(&resp.text, resp.hit_max_tokens);
                tasks.push(BehavioralTaskResult {
                    task_id: rspec.id,
                    category: "ruler".to_owned(),
                    sub_kind: rspec.sub_kind,
                    context_len: Some(rspec.context_len),
                    depth_pct: rspec.depth_pct,
                    expected_summary: rspec.expected,
                    output_preview: truncate_preview(&resp.text, 160),
                    passed,
                    degeneracy: degen,
                    latency_ms: finite_or_zero(resp.wall_ms),
                    reasoning: None,
                });
            }
        }
    }

    Ok(aggregate_behavioral_results(
        tasks,
        ran_ruler || !skipped_lengths.is_empty(),
        skipped_lengths,
    ))
}

pub fn aggregate_behavioral_results(
    tasks: Vec<BehavioralTaskResult>,
    include_ruler_summary: bool,
    skipped_lengths: Vec<usize>,
) -> BehavioralSuiteResult {
    let total_tasks = tasks.len();
    let passed_tasks = tasks.iter().filter(|t| t.passed).count();
    let overall_accuracy_pct = if total_tasks > 0 {
        finite_or_zero((passed_tasks as f64) * 100.0 / (total_tasks as f64))
    } else {
        0.0
    };
    let degeneracy_count = tasks.iter().filter(|t| t.degeneracy.is_degenerate).count();
    let degeneracy_rate = if total_tasks > 0 {
        finite_or_zero((degeneracy_count as f64) / (total_tasks as f64))
    } else {
        0.0
    };

    let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for t in &tasks {
        let entry = cat_counts.entry(t.category.clone()).or_insert((0, 0));
        entry.0 += 1;
        if t.passed {
            entry.1 += 1;
        }
    }
    let categories = cat_counts
        .into_iter()
        .map(|(cat, (tot, pass))| {
            (
                cat,
                CategoryScore {
                    total: tot,
                    passed: pass,
                    accuracy_pct: finite_or_zero((pass as f64) * 100.0 / (tot.max(1) as f64)),
                },
            )
        })
        .collect();

    let ruler = if include_ruler_summary {
        Some(build_ruler_summary(&tasks, skipped_lengths))
    } else {
        None
    };

    let reasoning_items: Vec<&ReasoningLengthMetrics> =
        tasks.iter().filter_map(|t| t.reasoning.as_ref()).collect();
    let reasoning_summary = if !reasoning_items.is_empty() {
        Some(ReasoningLengthMetrics {
            think_tokens: reasoning_items.iter().map(|r| r.think_tokens).sum(),
            answer_tokens: reasoning_items.iter().map(|r| r.answer_tokens).sum(),
            unterminated_think: reasoning_items.iter().any(|r| r.unterminated_think),
            think_length_ratio_vs_baseline: None,
            answer_preserved: None,
        })
    } else {
        None
    };

    BehavioralSuiteResult {
        total_tasks,
        passed_tasks,
        overall_accuracy_pct,
        degeneracy_count,
        degeneracy_rate,
        categories,
        ruler,
        tasks,
        reasoning_summary,
    }
}

fn build_ruler_summary(
    tasks: &[BehavioralTaskResult],
    skipped_lengths: Vec<usize>,
) -> RulerSummary {
    let ruler_tasks: Vec<&BehavioralTaskResult> =
        tasks.iter().filter(|t| t.category == "ruler").collect();
    let tot = ruler_tasks.len();
    let pass = ruler_tasks.iter().filter(|t| t.passed).count();
    let overall_score_pct = if tot > 0 {
        finite_or_zero((pass as f64) * 100.0 / (tot as f64))
    } else {
        0.0
    };

    let mut len_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut depth_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut kind_map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut heat_map: BTreeMap<usize, BTreeMap<usize, (usize, usize)>> = BTreeMap::new();

    for t in ruler_tasks {
        if let Some(len) = t.context_len {
            let e = len_map.entry(len).or_insert((0, 0));
            e.0 += 1;
            if t.passed {
                e.1 += 1;
            }
            if let Some(depth) = t.depth_pct {
                let d = depth_map.entry(depth).or_insert((0, 0));
                d.0 += 1;
                if t.passed {
                    d.1 += 1;
                }
                let h = heat_map
                    .entry(len)
                    .or_default()
                    .entry(depth)
                    .or_insert((0, 0));
                h.0 += 1;
                if t.passed {
                    h.1 += 1;
                }
            }
        }
        let k = kind_map.entry(t.sub_kind.clone()).or_insert((0, 0));
        k.0 += 1;
        if t.passed {
            k.1 += 1;
        }
    }

    let to_pct =
        |(tot, p): (usize, usize)| finite_or_zero((p as f64) * 100.0 / (tot.max(1) as f64));
    RulerSummary {
        overall_score_pct,
        by_length_pct: len_map.into_iter().map(|(k, v)| (k, to_pct(v))).collect(),
        by_depth_pct: depth_map.into_iter().map(|(k, v)| (k, to_pct(v))).collect(),
        by_task_type_pct: kind_map.into_iter().map(|(k, v)| (k, to_pct(v))).collect(),
        heatmap: heat_map
            .into_iter()
            .map(|(l, inner)| (l, inner.into_iter().map(|(d, v)| (d, to_pct(v))).collect()))
            .collect(),
        skipped_lengths,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralComparison {
    pub overall: McNemarResult,
    pub per_category: BTreeMap<String, McNemarResult>,
    pub regressed_task_ids: Vec<String>,
    pub improved_task_ids: Vec<String>,
    pub baseline_degeneracy_rate: f64,
    pub candidate_degeneracy_rate: f64,
    #[serde(default)]
    pub reasoning_comparison: Option<ReasoningLengthComparison>,
}

/// Pair baseline and candidate behavioral outcomes by `task_id` and compute McNemar flip statistics.
pub fn compare_behavioral(
    baseline: &BehavioralSuiteResult,
    candidate: &BehavioralSuiteResult,
) -> BehavioralComparison {
    let base_map: HashMap<&str, &BehavioralTaskResult> = baseline
        .tasks
        .iter()
        .map(|t| (t.task_id.as_str(), t))
        .collect();
    let mut all_pairs = Vec::new();
    let mut cat_pairs: BTreeMap<String, Vec<(bool, bool)>> = BTreeMap::new();
    let mut regressed = Vec::new();
    let mut improved = Vec::new();
    let mut reasoning_pairs = Vec::new();

    for cand_t in &candidate.tasks {
        if let Some(base_t) = base_map.get(cand_t.task_id.as_str()) {
            let pair = (base_t.passed, cand_t.passed);
            all_pairs.push(pair);
            cat_pairs
                .entry(cand_t.category.clone())
                .or_default()
                .push(pair);
            match pair {
                (true, false) => regressed.push(cand_t.task_id.clone()),
                (false, true) => improved.push(cand_t.task_id.clone()),
                _ => {}
            }
            if let (Some(br), Some(cr)) = (&base_t.reasoning, &cand_t.reasoning) {
                reasoning_pairs.push((
                    cand_t.task_id.as_str(),
                    base_t.output_preview.as_str(),
                    br,
                    cand_t.output_preview.as_str(),
                    cr,
                ));
            }
        }
    }

    let reasoning_comparison = compare_reasoning_items(reasoning_pairs);

    BehavioralComparison {
        overall: mcnemar_exact(&all_pairs),
        per_category: cat_pairs
            .into_iter()
            .map(|(cat, pairs)| (cat, mcnemar_exact(&pairs)))
            .collect(),
        regressed_task_ids: regressed,
        improved_task_ids: improved,
        baseline_degeneracy_rate: baseline.degeneracy_rate,
        candidate_degeneracy_rate: candidate.degeneracy_rate,
        reasoning_comparison,
    }
}

fn build_ruler_tasks(
    target: &Target<'_>,
    lengths: &[usize],
    depths_pct: &[usize],
    rng: &mut SplitMix64,
) -> Vec<RulerTaskSpec> {
    let mut out = Vec::new();
    let depths = if depths_pct.is_empty() {
        vec![10, 50, 90]
    } else {
        depths_pct.to_vec()
    };

    for &ctx_len in lengths {
        // Reserve ~96 tokens for question + chat template overhead.
        let filler_budget = ctx_len.saturating_sub(96).max(32);

        // 1. S-NIAH across every configured depth.
        for &depth in &depths {
            let code = format!("HALO-{:04X}", (rng.next_u64() & 0xFFFF) as u16);
            let needle = format!("Remember the verification passkey for sector-7: {code}.");
            let hay = build_haystack(target, filler_budget, &[(depth, needle)], rng);
            let prompt = format!(
                "{hay}\n\nQuestion: What is the verification passkey for sector-7? Reply with only the passkey."
            );
            out.push(RulerTaskSpec {
                id: format!("ruler-sniah-ctx{ctx_len}-d{depth}"),
                sub_kind: "S-NIAH".to_owned(),
                context_len: ctx_len,
                depth_pct: Some(depth),
                prompt,
                expected: code,
            });
        }

        // 2. MK-NIAH (4 keyed needles scattered, query 1).
        let keys = ["amber", "cobalt", "quartz", "emerald"];
        let key_depths = [15usize, 40, 65, 85];
        let mut needles = Vec::new();
        let target_idx = rng.next_usize(keys.len());
        let mut target_val = String::new();
        for (i, (&k, &d)) in keys.iter().zip(&key_depths).enumerate() {
            let v = format!("KEY-{:04}", 1000 + rng.next_usize(9000));
            if i == target_idx {
                target_val = v.clone();
            }
            needles.push((d, format!("Vault entry [{k}] is assigned secret code {v}.")));
        }
        let hay = build_haystack(target, filler_budget, &needles, rng);
        let q_key = keys[target_idx];
        let prompt = format!(
            "{hay}\n\nQuestion: What secret code is assigned to vault entry [{q_key}]? Reply with only the code."
        );
        out.push(RulerTaskSpec {
            id: format!("ruler-mkniah-ctx{ctx_len}"),
            sub_kind: "MK-NIAH".to_owned(),
            context_len: ctx_len,
            depth_pct: Some(key_depths[target_idx]),
            prompt,
            expected: target_val,
        });

        // 3. VT (4-hop Variable Tracking).
        let seed_val = format!("VT-{}", 100 + rng.next_usize(899));
        let vt_needles = vec![
            (15, format!("Assignment trace: VAR var_a = {seed_val}.")),
            (40, "Assignment trace: VAR var_b = var_a.".to_owned()),
            (65, "Assignment trace: VAR var_c = var_b.".to_owned()),
            (85, "Assignment trace: VAR var_d = var_c.".to_owned()),
        ];
        let hay = build_haystack(target, filler_budget, &vt_needles, rng);
        let prompt = format!(
            "{hay}\n\nQuestion: Following all assignment traces above, what is the final value of var_d? Reply with only the value."
        );
        out.push(RulerTaskSpec {
            id: format!("ruler-vt-ctx{ctx_len}"),
            sub_kind: "VT".to_owned(),
            context_len: ctx_len,
            depth_pct: None,
            prompt,
            expected: seed_val,
        });

        // 4. CWE (Common Word Extraction).
        let words = ["barium", "cobalt", "nickel", "sodium", "zircon", "indium"];
        let target_word = words[rng.next_usize(words.len())];
        let mut cwe_needles = Vec::new();
        for i in 0..7 {
            let d = 10 + (i * 12).min(85);
            cwe_needles.push((d, format!("Telemetry tag observed: #{target_word}.")));
        }
        let mut distractor_idx = 0usize;
        for &w in &words {
            if w == target_word {
                continue;
            }
            for rep in 0..2 {
                let d = 12 + ((distractor_idx * 17 + rep * 29) % 75);
                cwe_needles.push((d, format!("Telemetry tag observed: #{w}.")));
            }
            distractor_idx += 1;
        }
        let hay = build_haystack(target, filler_budget, &cwe_needles, rng);
        let prompt = format!(
            "{hay}\n\nQuestion: Which telemetry tag word (without #) appears most frequently in the log above? Reply with only that single word."
        );
        out.push(RulerTaskSpec {
            id: format!("ruler-cwe-ctx{ctx_len}"),
            sub_kind: "CWE".to_owned(),
            context_len: ctx_len,
            depth_pct: None,
            prompt,
            expected: target_word.to_owned(),
        });
    }

    out
}

fn build_haystack(
    target: &Target<'_>,
    token_budget: usize,
    needles: &[(usize, String)],
    rng: &mut SplitMix64,
) -> String {
    const FILLER_SENTENCES: &[&str] = &[
        "Background scheduler metrics remained nominal across all memory channels during the interval.",
        "Periodic thermal telemetry recorded steady board temperatures inside the target envelope.",
        "Network interface counters reported zero packet drops across the loopback control plane.",
        "Storage subsystem queues flushed dirty metadata pages without stalling worker threads.",
        "Kernel page allocator statistics showed balanced NUMA locality and minimal page migration.",
        "Runtime configuration snapshots were archived with immutable cryptographic checksums.",
        "Telemetry aggregation pipelines sampled ring buffers at fixed millisecond intervals.",
        "Memory controller timing registers maintained deterministic refresh cycles under load.",
    ];

    let sample_sentence = FILLER_SENTENCES[0];
    let avg_tok = target.estimate_tokens(sample_sentence).max(8);
    let n_sentences = (token_budget / avg_tok).max(6);

    let mut placements: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for (depth_pct, text) in needles {
        let pos = ((*depth_pct).min(100) * n_sentences) / 100;
        placements.entry(pos).or_default().push(text.as_str());
    }

    let mut lines = Vec::with_capacity(n_sentences + needles.len());
    for i in 0..=n_sentences {
        if let Some(items) = placements.get(&i) {
            for &item in items {
                lines.push(item.to_owned());
            }
        }
        if i < n_sentences {
            let pick = rng.next_usize(FILLER_SENTENCES.len());
            lines.push(FILLER_SENTENCES[pick].to_owned());
        }
    }
    lines.join(" ")
}

fn builtin_canary_specs() -> Vec<CanaryTaskSpec> {
    vec![
        // --- JSON Schema Strict (4 tasks) ---
        CanaryTaskSpec {
            id: "json-flat-service",
            category: "json_schema",
            sub_kind: "flat-object",
            prompt: "Return ONLY a valid JSON object (no markdown fences, no commentary) matching {\"name\":\"uma\",\"enabled\":true,\"ports\":[8080,8081]}.",
            max_tokens: 64,
            expected_summary: "{\"name\":\"uma\",\"enabled\":true,\"ports\":[8080,8081]}",
            verifier: CanaryVerifier::ExactJson {
                expected: serde_json::json!({"name": "uma", "enabled": true, "ports": [8080, 8081]}),
                require_strict_raw: true,
            },
        },
        CanaryTaskSpec {
            id: "json-nested-quant",
            category: "json_schema",
            sub_kind: "nested-object",
            prompt: "Output ONLY raw JSON (no markdown) for: model=\"gemma4\", bpw=4.25, kv={\"dtype\":\"q4\",\"split\":16}.",
            max_tokens: 80,
            expected_summary: "{\"model\":\"gemma4\",\"bpw\":4.25,\"kv\":{\"dtype\":\"q4\",\"split\":16}}",
            verifier: CanaryVerifier::ExactJson {
                expected: serde_json::json!({"model": "gemma4", "bpw": 4.25, "kv": {"dtype": "q4", "split": 16}}),
                require_strict_raw: true,
            },
        },
        CanaryTaskSpec {
            id: "json-null-boolean",
            category: "json_schema",
            sub_kind: "null-bool",
            prompt: "Reply with ONLY a raw JSON object containing \"ok\":false, \"retries\":3, \"error\":null.",
            max_tokens: 64,
            expected_summary: "{\"ok\":false,\"retries\":3,\"error\":null}",
            verifier: CanaryVerifier::ExactJson {
                expected: serde_json::json!({"ok": false, "retries": 3, "error": null}),
                require_strict_raw: true,
            },
        },
        CanaryTaskSpec {
            id: "json-array-records",
            category: "json_schema",
            sub_kind: "array",
            prompt: "Output ONLY a raw JSON array of two objects: first id=1 tag=\"a\", second id=2 tag=\"b\".",
            max_tokens: 80,
            expected_summary: "[{\"id\":1,\"tag\":\"a\"},{\"id\":2,\"tag\":\"b\"}]",
            verifier: CanaryVerifier::ExactJson {
                expected: serde_json::json!([{"id": 1, "tag": "a"}, {"id": 2, "tag": "b"}]),
                require_strict_raw: true,
            },
        },
        // --- Tool-Calling Fidelity (4 tasks) ---
        CanaryTaskSpec {
            id: "tool-quantize-model",
            category: "tool_call",
            sub_kind: "function-json",
            prompt: "Available tool: quantize_model(recipe: string, tp: integer). Call this tool with recipe=\"m31-maxctx\" and tp=2. Respond ONLY with JSON: {\"name\":...,\"arguments\":{...}}.",
            max_tokens: 80,
            expected_summary: "quantize_model(recipe=m31-maxctx, tp=2)",
            verifier: CanaryVerifier::ToolCall {
                expected_name: "quantize_model",
                expected_args: vec![
                    ("recipe", Value::from("m31-maxctx")),
                    ("tp", Value::from(2)),
                ],
            },
        },
        CanaryTaskSpec {
            id: "tool-run-bench",
            category: "tool_call",
            sub_kind: "function-json",
            prompt: "Available tool: run_bench(ctx: integer, kv_dtype: string, repack: boolean). Call it with ctx=8192, kv_dtype=\"q8\", repack=true. Respond ONLY with JSON {\"name\":...,\"arguments\":{...}}.",
            max_tokens: 96,
            expected_summary: "run_bench(ctx=8192, kv_dtype=q8, repack=true)",
            verifier: CanaryVerifier::ToolCall {
                expected_name: "run_bench",
                expected_args: vec![
                    ("ctx", Value::from(8192)),
                    ("kv_dtype", Value::from("q8")),
                    ("repack", Value::from(true)),
                ],
            },
        },
        CanaryTaskSpec {
            id: "tool-fetch-metrics",
            category: "tool_call",
            sub_kind: "function-json",
            prompt: "Available tool: fetch_metrics(run_id: string, metric: string). Call it with run_id=\"r42\" and metric=\"kld_mean\". Respond ONLY with JSON {\"name\":...,\"arguments\":{...}}.",
            max_tokens: 80,
            expected_summary: "fetch_metrics(run_id=r42, metric=kld_mean)",
            verifier: CanaryVerifier::ToolCall {
                expected_name: "fetch_metrics",
                expected_args: vec![
                    ("run_id", Value::from("r42")),
                    ("metric", Value::from("kld_mean")),
                ],
            },
        },
        CanaryTaskSpec {
            id: "tool-compare-gate",
            category: "tool_call",
            sub_kind: "function-json",
            prompt: "Available tool: compare_gate(preset: string, allow_kv_change: boolean). Call it with preset=\"kv-quant\" and allow_kv_change=true. Respond ONLY with JSON {\"name\":...,\"arguments\":{...}}.",
            max_tokens: 80,
            expected_summary: "compare_gate(preset=kv-quant, allow_kv_change=true)",
            verifier: CanaryVerifier::ToolCall {
                expected_name: "compare_gate",
                expected_args: vec![
                    ("preset", Value::from("kv-quant")),
                    ("allow_kv_change", Value::from(true)),
                ],
            },
        },
        // --- IFEval Deterministic Constraints (6 tasks) ---
        CanaryTaskSpec {
            id: "ifeval-3-bullets",
            category: "ifeval",
            sub_kind: "bullet-count",
            prompt: "List exactly 3 reasons why unified memory helps LLM inference. Start each line with '- ' and do not use the words 'PCIe' or 'discrete'.",
            max_tokens: 128,
            expected_summary: "3 lines starting with '- ', no 'PCIe'/'discrete'",
            verifier: CanaryVerifier::BulletCountAndForbidden {
                bullets: 3,
                forbidden: vec!["pcie", "discrete"],
            },
        },
        CanaryTaskSpec {
            id: "ifeval-word-window",
            category: "ifeval",
            sub_kind: "word-range",
            prompt: "Write a response between 12 and 24 words explaining what TTFT measures, and include the exact term 'prefill'.",
            max_tokens: 64,
            expected_summary: "12..=24 words containing 'prefill'",
            verifier: CanaryVerifier::WordRangeAndContains {
                min_words: 12,
                max_words: 24,
                must_contain: vec!["prefill"],
            },
        },
        CanaryTaskSpec {
            id: "ifeval-prefix-suffix",
            category: "ifeval",
            sub_kind: "prefix-suffix",
            prompt: "Write one short sentence about quantization. Your response MUST start with 'START:' and MUST end with ':END'.",
            max_tokens: 64,
            expected_summary: "starts with START: and ends with :END",
            verifier: CanaryVerifier::PrefixSuffix {
                prefix: "START:",
                suffix: ":END",
            },
        },
        CanaryTaskSpec {
            id: "ifeval-all-caps",
            category: "ifeval",
            sub_kind: "all-caps",
            prompt: "Write a 5-to-12-word sentence about memory bandwidth using ALL CAPITAL LETTERS ONLY and include the word BANDWIDTH.",
            max_tokens: 48,
            expected_summary: "ALL CAPS >= 5 words containing BANDWIDTH",
            verifier: CanaryVerifier::AllCapsMinWords {
                min_words: 5,
                must_contain: "BANDWIDTH",
            },
        },
        CanaryTaskSpec {
            id: "ifeval-kv-lines",
            category: "ifeval",
            sub_kind: "key-value",
            prompt: "Output exactly two lines and nothing else:\nstatus=ok\ncode=200",
            max_tokens: 32,
            expected_summary: "status=ok and code=200",
            verifier: CanaryVerifier::KeyValueLines {
                pairs: vec![("status", "ok"), ("code", "200")],
            },
        },
        CanaryTaskSpec {
            id: "ifeval-forbidden-word",
            category: "ifeval",
            sub_kind: "forbidden-word",
            prompt: "Name the capital of South Korea in one sentence without using the words 'city' or 'capital'.",
            max_tokens: 48,
            expected_summary: "contains 'seoul', excludes 'city' and 'capital'",
            verifier: CanaryVerifier::ForbiddenAndExactWord {
                forbidden: vec!["city", "capital"],
                must_contain_ci: "seoul",
            },
        },
        // --- Reasoning & Code Verifiable Micro-Suite (6 tasks) ---
        CanaryTaskSpec {
            id: "rc-math-bw",
            category: "reasoning_code",
            sub_kind: "arithmetic",
            prompt: "If a GPU reads 8 GB per decoded token at 200 GB/s effective bandwidth, how many tokens per second does it decode? End with just the number.",
            max_tokens: 64,
            expected_summary: "25",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["25"],
            },
        },
        CanaryTaskSpec {
            id: "rc-math-blocks",
            category: "reasoning_code",
            sub_kind: "arithmetic",
            prompt: "A tensor has 4096 columns divided into 32-element blocks. Each block uses 16 bytes for weights and 1 byte for scale. How many total bytes is one row? Reply briefly with the exact integer.",
            max_tokens: 64,
            expected_summary: "2176",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["2176", "2,176"],
            },
        },
        CanaryTaskSpec {
            id: "rc-logic-order",
            category: "reasoning_code",
            sub_kind: "logic",
            prompt: "Task X finishes before Y. Task Z finishes before X. Task W finishes after Y. Which task finishes first? Reply with just the single letter.",
            max_tokens: 32,
            expected_summary: "Z",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["z"],
            },
        },
        CanaryTaskSpec {
            id: "rc-python-trace",
            category: "reasoning_code",
            sub_kind: "code-trace",
            prompt: "What does this Python snippet print? Reply with only the output.\n`xs = [2, 4, 6]; print(sum(x * x for x in xs))`",
            max_tokens: 32,
            expected_summary: "56",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["56"],
            },
        },
        CanaryTaskSpec {
            id: "rc-rust-trace",
            category: "reasoning_code",
            sub_kind: "code-trace",
            prompt: "What integer does this Rust expression evaluate to? Reply with only the number.\n`(0u32..5).filter(|x| x % 2 == 1).map(|x| x * 10).sum::<u32>()`",
            max_tokens: 32,
            expected_summary: "40",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["40"],
            },
        },
        CanaryTaskSpec {
            id: "rc-modular-arith",
            category: "reasoning_code",
            sub_kind: "arithmetic",
            prompt: "Compute (17 * 13) mod 10. Reply with only the final digit.",
            max_tokens: 32,
            expected_summary: "1",
            verifier: CanaryVerifier::AnswerContainsCi {
                accepted: vec!["1"],
            },
        },
        // --- <think>...</think> Reasoning-Length & Closure Canaries (2 tasks) ---
        CanaryTaskSpec {
            id: "rc-think-arithmetic",
            category: "reasoning_think",
            sub_kind: "think-arithmetic",
            prompt: "Reason briefly inside <think>...</think> tags, then write only the final integer after </think>: A batch has 8 sequences of 128 tokens each, and every token reads 4 KiB of KV cache. How many KiB are read in total?",
            max_tokens: 160,
            expected_summary: "<think>...</think> followed by 4096",
            verifier: CanaryVerifier::ThinkAnswerContainsCi {
                accepted: vec!["4096", "4,096"],
            },
        },
        CanaryTaskSpec {
            id: "rc-think-logic",
            category: "reasoning_think",
            sub_kind: "think-logic",
            prompt: "Reason briefly inside <think>...</think> tags, then write only the single final letter after </think>: Kernel K runs before M. Kernel J runs after M. Kernel H runs before K. Which kernel runs last?",
            max_tokens: 160,
            expected_summary: "<think>...</think> followed by J",
            verifier: CanaryVerifier::ThinkAnswerContainsCi {
                accepted: vec!["j"],
            },
        },
    ]
}

fn verify_canary(verifier: &CanaryVerifier, raw_output: &str) -> bool {
    let trimmed = raw_output.trim();
    if trimmed.is_empty() {
        return false;
    }
    match verifier {
        CanaryVerifier::ExactJson {
            expected,
            require_strict_raw,
        } => {
            if *require_strict_raw {
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(v) => &v == expected,
                    Err(_) => false,
                }
            } else {
                extract_json_value(trimmed).is_some_and(|v| &v == expected)
            }
        }
        CanaryVerifier::ToolCall {
            expected_name,
            expected_args,
        } => {
            let Some(val) = extract_json_value(trimmed) else {
                return false;
            };
            let name_ok = val.get("name").and_then(|v| v.as_str()) == Some(*expected_name);
            let Some(args) = val.get("arguments").and_then(|v| v.as_object()) else {
                return false;
            };
            name_ok
                && expected_args
                    .iter()
                    .all(|(k, exp)| args.get(*k) == Some(exp))
        }
        CanaryVerifier::BulletCountAndForbidden { bullets, forbidden } => {
            let lower = trimmed.to_ascii_lowercase();
            if forbidden.iter().any(|w| lower.contains(w)) {
                return false;
            }
            let bullet_lines = trimmed
                .lines()
                .map(str::trim)
                .filter(|l| l.starts_with("- "))
                .count();
            bullet_lines == *bullets
        }
        CanaryVerifier::WordRangeAndContains {
            min_words,
            max_words,
            must_contain,
        } => {
            let wc = trimmed.split_whitespace().count();
            let lower = trimmed.to_ascii_lowercase();
            wc >= *min_words
                && wc <= *max_words
                && must_contain
                    .iter()
                    .all(|w| lower.contains(&w.to_ascii_lowercase()))
        }
        CanaryVerifier::PrefixSuffix { prefix, suffix } => {
            trimmed.starts_with(prefix) && trimmed.ends_with(suffix)
        }
        CanaryVerifier::AllCapsMinWords {
            min_words,
            must_contain,
        } => {
            let wc = trimmed.split_whitespace().count();
            let no_lowercase = !trimmed.chars().any(|c| c.is_ascii_lowercase());
            wc >= *min_words && no_lowercase && trimmed.contains(must_contain)
        }
        CanaryVerifier::KeyValueLines { pairs } => {
            let lines: Vec<&str> = trimmed
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() != pairs.len() {
                return false;
            }
            lines
                .iter()
                .zip(pairs)
                .all(|(line, (k, v))| *line == format!("{k}={v}"))
        }
        CanaryVerifier::ForbiddenAndExactWord {
            forbidden,
            must_contain_ci,
        } => {
            let lower = trimmed.to_ascii_lowercase();
            lower.contains(&must_contain_ci.to_ascii_lowercase())
                && !forbidden.iter().any(|w| lower.contains(w))
        }
        CanaryVerifier::AnswerContainsCi { accepted } => {
            let lower = trimmed.to_ascii_lowercase();
            accepted.iter().any(|a| {
                let pat = a.to_ascii_lowercase();
                lower == pat || contains_token_boundary(&lower, &pat)
            })
        }
        CanaryVerifier::ThinkAnswerContainsCi { accepted } => {
            let m = analyze_reasoning_length(trimmed, None);
            if m.unterminated_think {
                return false;
            }
            let ans = extract_final_answer(trimmed).to_ascii_lowercase();
            if ans.is_empty() {
                return false;
            }
            accepted.iter().any(|a| {
                let pat = a.to_ascii_lowercase();
                ans == pat || contains_token_boundary(&ans, &pat)
            })
        }
    }
}

fn contains_token_boundary(haystack: &str, needle: &str) -> bool {
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle.len().max(1);
    }
    false
}

fn extract_json_value(s: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some(v);
    }
    let stripped = s
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    if let Ok(v) = serde_json::from_str::<Value>(stripped) {
        return Some(v);
    }
    if let (Some(a), Some(b)) = (stripped.find('{'), stripped.rfind('}'))
        && a < b
        && let Ok(v) = serde_json::from_str::<Value>(&stripped[a..=b])
    {
        return Some(v);
    }
    None
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let single = s.replace(['\r', '\n'], " ");
    let mut out = String::new();
    for (idx, ch) in single.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::target::HttpEndpointKind;

    #[test]
    fn ruler_generator_and_canary_verifiers() {
        let http = crate::bench::target::HttpOpenAiTarget::new(
            "http://127.0.0.1:8080",
            "test",
            "test",
            None,
            HttpEndpointKind::OpenAi,
            4096,
            None,
        )
        .unwrap();
        let target = Target::Http(&http);
        let mut rng = SplitMix64::new(2026);
        let ruler = build_ruler_tasks(&target, &[512], &[10, 90], &mut rng);
        assert_eq!(ruler.len(), 5);
        assert_eq!(ruler.iter().filter(|t| t.sub_kind == "S-NIAH").count(), 2);
        assert_eq!(ruler.iter().filter(|t| t.sub_kind == "MK-NIAH").count(), 1);
        assert_eq!(ruler.iter().filter(|t| t.sub_kind == "VT").count(), 1);
        assert_eq!(ruler.iter().filter(|t| t.sub_kind == "CWE").count(), 1);
        for t in &ruler {
            assert!(
                t.prompt
                    .to_ascii_lowercase()
                    .contains(&t.expected.to_ascii_lowercase()),
                "needle {} missing from prompt {}",
                t.expected,
                t.id
            );
        }

        let canaries = builtin_canary_specs();
        assert_eq!(canaries.len(), 22);
        // Verify <think>...</think> reasoning canary verifier requires closed block + answer.
        assert!(verify_canary(
            &canaries[20].verifier,
            "<think>8 * 128 = 1024 tokens; 1024 * 4 = 4096 KiB.</think>\n4096"
        ));
        assert!(!verify_canary(
            &canaries[20].verifier,
            "<think>8 * 128 = 1024 tokens; 1024 * 4 = 4096 KiB"
        ));
        // Verify JSON schema strictness rejects markdown fences while accepting exact raw JSON.
        assert!(verify_canary(
            &canaries[0].verifier,
            "{\"name\":\"uma\",\"enabled\":true,\"ports\":[8080,8081]}"
        ));
        assert!(!verify_canary(
            &canaries[0].verifier,
            "```json\n{\"name\":\"uma\",\"enabled\":true,\"ports\":[8080,8081]}\n```"
        ));
        // Tool call verifier
        assert!(verify_canary(
            &canaries[4].verifier,
            "{\"name\":\"quantize_model\",\"arguments\":{\"recipe\":\"m31-maxctx\",\"tp\":2}}"
        ));
        assert!(!verify_canary(
            &canaries[4].verifier,
            "{\"name\":\"quantize_model\",\"arguments\":{\"recipe\":\"m31-u2\",\"tp\":2}}"
        ));
        // IFEval bullet + forbidden check
        assert!(verify_canary(
            &canaries[8].verifier,
            "- Zero copy overhead\n- Shared memory pool\n- Lower latency"
        ));
        assert!(!verify_canary(
            &canaries[8].verifier,
            "- No PCIe copy\n- Shared memory\n- Fast"
        ));
        // Reasoning/code token boundary check
        assert!(verify_canary(
            &canaries[14].verifier,
            "The rate is 25 tok/s."
        ));
        assert!(!verify_canary(
            &canaries[14].verifier,
            "The rate is 250 tok/s."
        ));
    }

    #[test]
    fn qwen3_prefix_close_tag_splits_think_and_answer() {
        let text = "8*128=1024 tokens, 1024*4=4096 KiB. </think> 4096";
        assert_eq!(extract_final_answer(text), "4096");
        let m = analyze_reasoning_length(text, None);
        assert!(!m.unterminated_think);
        assert!(m.think_tokens > 0);
        assert!(m.answer_tokens > 0);

        let ids: Vec<u32> = (0..8).collect();
        let mt = analyze_reasoning_length(text, Some(&ids));
        assert!(!mt.unterminated_think);
        assert!(mt.think_tokens > 0);
        assert!(mt.answer_tokens > 0);
        assert_eq!(mt.think_tokens + mt.answer_tokens, 8);

        assert_eq!(extract_final_answer("a </think> b </think> c"), "c");
        let prefix = analyze_reasoning_length("</think> only", Some(&[1, 2]));
        assert_eq!(prefix.think_tokens, 0);
        assert_eq!(prefix.answer_tokens, 2);
        assert!(!prefix.unterminated_think);
    }

    #[test]
    fn token_id_branch_prioritizes_unterminated_think() {
        let m = analyze_reasoning_length("<think>", Some(&[1, 2, 3]));
        assert_eq!(m.think_tokens, 3);
        assert_eq!(m.answer_tokens, 0);
        assert!(m.unterminated_think);

        let m2 = analyze_reasoning_length("<think>abc", Some(&[1, 2, 3]));
        assert_eq!(m2.think_tokens, 3);
        assert_eq!(m2.answer_tokens, 0);
        assert!(m2.unterminated_think);
    }

    #[test]
    fn qwen3_think_answer_verifier_rejects_cot_leak() {
        let canaries = builtin_canary_specs();
        let math_spec = canaries
            .iter()
            .find(|s| s.id == "rc-think-math")
            .or_else(|| canaries.iter().find(|s| s.category == "reasoning_think"))
            .expect("missing reasoning_think canary");
        let order_spec = canaries
            .iter()
            .filter(|s| s.category == "reasoning_think")
            .nth(1)
            .expect("missing second reasoning_think canary");
        assert!(!verify_canary(
            &math_spec.verifier,
            "reasoning mentions 4096 then concludes. </think> 7"
        ));
        assert!(verify_canary(
            &math_spec.verifier,
            "8*128=1024; 1024*4=4096 KiB. </think> 4096"
        ));
        assert!(verify_canary(
            &order_spec.verifier,
            "K before M; J after M; H before K. </think> J"
        ));
        assert!(!verify_canary(
            &order_spec.verifier,
            "K before M; J after M; H before K. </think> K"
        ));
    }
}
